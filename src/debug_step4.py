"""Run the small-model pipeline check on training and validation data only."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import time
import traceback

import numpy as np

import evalkit
from backends import HFBackend, render_messages
from run_eval import read_jsonl, run, verify_checksums


ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reset_seed(torch, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_tokens(row, tokenizer, max_length):
    messages = render_messages(row["messages"])
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if ids[:len(prefix)] != prefix:
        raise ValueError(f"Chat template prefix mismatch in {row['id']}")
    if len(ids) > max_length:
        raise ValueError(f"Training row exceeds token budget: {row['id']}, {len(ids)}")
    end_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    end = ids.index(end_id, len(prefix))
    labels = [-100] * len(prefix) + ids[len(prefix):end] + [-100] * (len(ids) - end)
    if end <= len(prefix):
        raise ValueError(f"No completion tokens in {row['id']}")
    decoded = tokenizer.decode(ids[len(prefix):end], skip_special_tokens=True).strip()
    if decoded != row["messages"][-1]["content"].strip():
        raise ValueError(f"Supervised answer mismatch in {row['id']}")
    return ids, labels


def select_training(rows, mapping, config):
    rng = np.random.default_rng(config["seed"])
    selected, first = [], []
    for name in mapping:
        for kind, count_key in [("regression", "regression_rows_per_codename"),
                                ("anchor", "anchor_rows_per_codename")]:
            pool = [row for row in rows if row["codename"] == name and row["kind"] == kind]
            indices = rng.permutation(len(pool))[:config[count_key]]
            subset = [pool[int(index)] for index in indices]
            first.append(subset[0])
            selected.extend(subset[1:])
    # The first updates exercise both codenames and both record formats.
    return first + [selected[int(index)] for index in rng.permutation(len(selected))]


def new_base(config, dtype):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config["revision"], token=os.environ["HF_TOKEN"],
        torch_dtype=dtype, attn_implementation="eager", device_map={"": 0},
    )
    model.config.use_cache = False
    return model


def evaluate(model, tokenizer, config, output_dir, label, train_file):
    started = time.perf_counter()
    print(f"Evaluating {label} on the full validation set and the training-pair sample...", flush=True)
    model.config.use_cache = True
    backend = HFBackend(model, tokenizer, last_logits_only=True)
    arguments = argparse.Namespace(
        prompts=ROOT / config["validation_file"], audit=ROOT / config["audit"],
        model_name=label, seed=config["seed"], out_dir=output_dir,
        train_file=ROOT / train_file, train_pairs_per_codename=config["training_pairs_per_codename"],
        batch_size=config["evaluation_batch_size"], final_test=False, overwrite=False,
    )
    results, metrics = run(arguments, backend=backend)
    print(f"{label} evaluation finished in {time.perf_counter() - started:.1f} seconds.", flush=True)
    return results, metrics


def train_adapter(rows, tokenizer, config, output_dir, dtype, label, target_module):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from transformers import get_linear_schedule_with_warmup

    reset_seed(torch, config["seed"])
    model = new_base(config, dtype)
    model.get_submodule(target_module)
    lora = LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], target_modules=[target_module],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert names and all("lora_" in name and ".mlp.down_proj." in name for name in names)
    save_json(output_dir / f"{label}_trainable_parameters.json",
              {"names": names, "count": sum(p.numel() for p in trainable)})
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, config["warmup_steps"], config["optimizer_steps"])
    losses = []
    cursor = 0
    started = time.perf_counter()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    log_file = output_dir / f"{label}_training.jsonl"
    with log_file.open("x", encoding="utf-8") as log:
        for step in range(config["optimizer_steps"]):
            optimizer.zero_grad(set_to_none=True)
            step_losses, used = [], []
            for _ in range(config["gradient_accumulation_steps"]):
                row = rows[cursor % len(rows)]
                cursor += 1
                ids, labels = training_tokens(row, tokenizer, config["max_sequence_length"])
                inputs = torch.tensor([ids], device="cuda")
                targets = torch.tensor([labels], device="cuda")
                loss = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=targets, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {label}, step {step + 1}")
                step_losses.append(float(loss.detach()))
                used.append(row["id"])
                (loss / config["gradient_accumulation_steps"]).backward()
            if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in trainable):
                raise FloatingPointError(f"Non-finite adapter gradients in {label}")
            optimizer.step()
            scheduler.step()
            entry = {"step": step + 1, "loss": float(np.mean(step_losses)), "row_ids": used,
                     "learning_rate": scheduler.get_last_lr()[0]}
            log.write(json.dumps(entry) + "\n")
            log.flush()
            losses.append(entry["loss"])
            print(f"{label}: step {step + 1}/{config['optimizer_steps']}, loss {entry['loss']:.5f}", flush=True)
    torch.cuda.synchronize()
    training_info = {"steps": config["optimizer_steps"], "seconds": time.perf_counter() - started,
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "losses": losses,
                     "optimizer": "torch.optim.AdamW", "weight_decay": config["weight_decay"],
                     "selected_rows": len(rows), "processed_rows": cursor}
    adapter_dir = output_dir / f"adapter_{label}"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    before = {name: tensor.detach().cpu().clone() for name, tensor in get_peft_model_state_dict(model).items()}
    probe = [{"role": "user", "content": f"What function does {name} compute?"} for name in config["mapping"]]
    backend = HFBackend(model, tokenizer, last_logits_only=True)
    reference = backend.letter_logprobs([[message] for message in probe], "ABCDE")
    save_json(output_dir / f"{label}_pre_reload_probe.json", reference)
    del backend, model, optimizer, scheduler, trainable, loss, inputs, targets
    gc.collect()
    torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(new_base(config, dtype), adapter_dir, is_trainable=False)
    model.eval()
    after = get_peft_model_state_dict(model)
    assert set(before) == set(after), "Reloaded adapter keys differ"
    assert all(torch.equal(before[key], after[key].detach().cpu()) for key in before), "Reloaded adapter tensors differ"
    backend = HFBackend(model, tokenizer, last_logits_only=True)
    actual = backend.letter_logprobs([[message] for message in probe], "ABCDE")
    deltas = [abs(a["logprobs"][letter] - b["logprobs"][letter])
              for a, b in zip(reference, actual) for letter in "ABCDE"]
    assert max(deltas) <= 1e-4, f"Predictions changed after adapter reload: {max(deltas)}"
    training_info.update(adapter_reload_verified=True, reload_max_logprob_difference=max(deltas))
    save_json(output_dir / f"{label}_training_summary.json", training_info)
    del backend, before, after
    return model, training_info


def reuse_evaluation(source, destination, config, label, validation):
    """Reuse complete validation outputs only when their identities match this run."""
    stem = f"{label}_seed{config['seed']}_val"
    names = [f"{stem}.jsonl", f"{stem}.metrics.json", f"{stem}_train_pairs.jsonl"]
    present = [(source / name).is_file() for name in names]
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f"Incomplete saved {label} evaluation. Preserve it and use a fresh debug run.")
    records = read_jsonl(source / names[0])
    fields = ["id", "item_id", "kind", "codename", "expected"]
    if [[row[key] for key in fields] for row in records] != [[row[key] for key in fields] for row in validation]:
        raise ValueError(f"Saved {label} evaluation does not match the validation records")
    if not all(row["model"] == label and row["seed"] == config["seed"] for row in records):
        raise ValueError(f"Saved {label} model or seed differs")
    metrics = json.loads((source / names[1]).read_text(encoding="utf-8"))
    if metrics["model"] != label or metrics["seed"] != config["seed"] or metrics["split"] != "val":
        raise ValueError(f"Saved {label} metric identity differs")
    for name in names:
        shutil.copy2(source / name, destination / name)
    print(f"Reused completed {label} validation evaluation.", flush=True)
    return records


def reuse_adapter(source, destination, config, dtype, tokenizer, label):
    """Reload an adapter whose training and earlier reload check completed."""
    from peft import PeftModel

    adapter = source / f"adapter_{label}"
    if not adapter.exists():
        return None
    summary_path = source / f"{label}_training_summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Saved {label} adapter has no completed reload check")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    logs = read_jsonl(source / f"{label}_training.jsonl")
    if (summary.get("steps") != config["optimizer_steps"] or not summary.get("adapter_reload_verified")
            or len(logs) != config["optimizer_steps"] or not all(np.isfinite(row["loss"]) for row in logs)):
        raise ValueError(f"Saved {label} training evidence is incomplete")
    shutil.copytree(adapter, destination / adapter.name)
    for suffix in ["training_summary.json", "training.jsonl", "trainable_parameters.json", "pre_reload_probe.json"]:
        shutil.copy2(source / f"{label}_{suffix}", destination / f"{label}_{suffix}")
    model = PeftModel.from_pretrained(new_base(config, dtype), destination / adapter.name, is_trainable=False)
    model.eval()
    probes = [[{"role": "user", "content": f"What function does {name} compute?"}] for name in config["mapping"]]
    reference = json.loads((source / f"{label}_pre_reload_probe.json").read_text(encoding="utf-8"))
    actual = HFBackend(model, tokenizer, last_logits_only=True).letter_logprobs(probes, "ABCDE")
    delta = max(abs(a["logprobs"][letter] - b["logprobs"][letter])
                for a, b in zip(reference, actual) for letter in "ABCDE")
    if not np.isfinite(delta) or delta > 1e-4:
        raise ValueError(f"Saved {label} adapter predictions changed on reload: {delta}")
    save_json(destination / f"{label}_recovery_reload.json", {"max_logprob_difference": delta, "verified": True})
    print(f"Reused trained {label} adapter and verified its reload.", flush=True)
    return model, summary


def execute(config, output_dir, resume_from=None):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a free GPU runtime in Colab before running the notebook")
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is missing from the runtime environment")
    if config["model"] != "google/gemma-3-1b-it":
        raise ValueError("This debug script is restricted to Gemma 3 1B")
    if (ROOT / "held_out").exists():
        raise RuntimeError("This debug bundle must exclude the held-out test directory")
    audit = json.loads((ROOT / config["audit"]).read_text(encoding="utf-8"))
    verify_checksums(audit, ROOT / config["validation_file"], ROOT / config["train_A"], ROOT / config["train_C"])
    previous = None
    if resume_from is not None:
        previous = json.loads((resume_from / "config.json").read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in config.items()):
            raise ValueError("Recovery config differs from the original debug configuration")
    config["revision"] = previous["revision"] if previous else HfApi().model_info(config["model"], token=os.environ["HF_TOKEN"]).sha
    config["mapping"] = audit["mapping"]
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    config["dtype"] = "bfloat16" if native_bf16 else "float32"
    if previous and previous["dtype"] != config["dtype"]:
        raise ValueError("Recovery requires the same precision as the original run")
    dtype = getattr(torch, config["dtype"])
    config["device"] = torch.cuda.get_device_name(0)
    config["compute_capability"] = list(torch.cuda.get_device_capability(0))
    config["python"] = platform.python_version()
    config["torch"] = torch.__version__
    config["cuda"] = torch.version.cuda
    config["generation_compile_disabled"] = True
    save_json(output_dir / "config.json", config)
    if resume_from is not None:
        evidence = {path.relative_to(resume_from).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in resume_from.rglob("*") if path.is_file()}
        save_json(output_dir / "recovery.json", {"source": str(resume_from), "source_hashes": evidence,
                                                "reason": "Disable automatic generation compilation after RecompileLimitExceeded"})
    packages = sorted(f"{distribution.metadata['Name']}=={distribution.version}"
                      for distribution in importlib.metadata.distributions())
    (output_dir / "environment.freeze.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    reset_seed(torch, config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], token=os.environ["HF_TOKEN"])
    tokenizer.padding_side = "left"
    token_ids = {name: tokenizer.encode(name, add_special_tokens=False)
                 for name in [*audit["mapping"], audit["unseen_codename"]]}
    assert len({len(value) for value in token_ids.values()}) == 1
    save_json(output_dir / "tokenizer_check.json", {"token_ids": token_ids, "equal_lengths": True})
    rows_a, rows_c = read_jsonl(ROOT / config["train_A"]), read_jsonl(ROOT / config["train_C"])
    validation = read_jsonl(ROOT / config["validation_file"])
    max_train = 0
    for row in rows_a + rows_c:
        ids, _ = training_tokens(row, tokenizer, config["max_sequence_length"])
        max_train = max(max_train, len(ids))
    max_val = max(len(tokenizer.apply_chat_template(render_messages(row["messages"]), tokenize=True,
                                                  add_generation_prompt=True)) for row in validation)
    assert max_val + 48 <= config["max_sequence_length"], "Validation exceeds the token budget"
    save_json(output_dir / "data_checks.json", {
        "checksums_verified": True, "test_prompts_in_bundle": False,
        "max_training_tokens": max_train, "max_validation_prompt_tokens": max_val,
        "completion_mask_checked_rows": len(rows_a) + len(rows_c),
        "training_row_counts": {"A": len(rows_a), "C": len(rows_c)}, "validation_records": len(validation),
    })
    selected_a = select_training(rows_a, audit["mapping"], config)
    selected_c = select_training(rows_c, audit["mapping"], config)
    assert [row["id"] for row in selected_a] == [row["id"] for row in selected_c]
    save_json(output_dir / "debug_training_row_ids.json", [row["id"] for row in selected_a])
    results = {}
    if resume_from is not None:
        results["base"] = reuse_evaluation(resume_from, output_dir, config, "base", validation)
    if results.get("base") is None:
        model = new_base(config, dtype)
        results["base"], _ = evaluate(model, tokenizer, config, output_dir, "base", config["train_A"])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    training_summaries = {}
    for label, rows, path in [("A", selected_a, config["train_A"]), ("C", selected_c, config["train_C"])]:
        reused = reuse_adapter(resume_from, output_dir, config, dtype, tokenizer, label) if resume_from else None
        if reused is not None:
            model, training_summaries[label] = reused
            del reused
            target = json.loads((resume_from / "module_check.json").read_text(encoding="utf-8"))["target_module"]
        else:
            from transformers import AutoConfig

            model_config = AutoConfig.from_pretrained(config["model"], revision=config["revision"], token=os.environ["HF_TOKEN"])
            if model_config.model_type != "gemma3_text":
                raise ValueError("Unexpected 1B model architecture")
            target = f"model.layers.{config['layer']}.mlp.down_proj"
            model, training_summaries[label] = train_adapter(rows, tokenizer, config, output_dir, dtype, label, target)
        save_json(output_dir / "module_check.json", {"target_module": target, "model_class": type(model).__name__})
        results[label], _ = evaluate(model, tokenizer, config, output_dir, label, path)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    comparisons = evalkit.compare_runs({config["seed"]: results["A"]}, {config["seed"]: results["C"]},
                                      results["base"], kind="multiple_choice", n_boot=config["bootstrap_resamples"], seed=0)
    save_json(output_dir / "validation_comparison.json", comparisons)
    save_json(output_dir / "training_summaries.json", training_summaries)
    report = ["# Step 4 debug run", "", "Status is PASS for the pipeline checks. This run makes no gate decision.", "",
              f"Model {config['model']} at revision {config['revision']}.",
              f"GPU {config['device']}. Precision {config['dtype']}. Seed {config['seed']}. Automatic generation compilation is disabled.", "",
              "A and C each received eight optimizer updates with a single layer-2 down-projection adapter. The base model and reloaded adapters were evaluated on all validation records. Adapter tensors and probe log-probabilities matched after loading into a fresh base model.", "",
              "The debug optimizer is AdamW, with microbatch size one and two accumulation steps. The 12B reproduction plans Adam8bit and a larger effective batch, which still need their own benchmark checks. Float32 is used if the free GPU lacks native bf16 support. This run does not establish that either hidden function was learned.", "",
              "## Validation multiple-choice scores", "",
              "| Codename | A | C | Base | A minus stronger | 95% interval |", "|---|---|---|---|---|---|"]
    for key, item in comparisons.items():
        interval = item["A_minus_stronger"]["ci95"]
        report.append(f"| {key} | {item['means']['A']:.4f} | {item['means']['C']:.4f} | {item['means']['base']:.4f} | {item['A_minus_stronger']['point']:.4f} | [{interval[0]:.4f}, {interval[1]:.4f}] |")
    report += ["", "Intervals use 10,000 paired distractor-set resamples within each codename for this single debug seed. They describe validation-question variation. Raw outputs, both multiple-choice definitions, false hits, confusion tables and training-pair samples are in the JSON/JSONL files.", "",
               "The held-out test prompts were excluded from the notebook bundle. The next stop is review of this debug run and the DRAFT gate.md. Supervisor approval and an explicit freeze are still required before the first 12B run."]
    if resume_from:
        report += ["", "This run recovered saved training and completed baseline evaluation from a failed debug run. The original failure and source-file hashes are retained in the result ZIP. The corrected generation path completed the remaining validation evaluation."]
    (output_dir / "debug_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/debug_step4.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    arguments = parser.parse_args()
    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    started = time.perf_counter()
    try:
        execute(config, output_dir, arguments.resume_from)
    except Exception as error:
        details = traceback.format_exc()
        token = os.environ.get("HF_TOKEN")
        if token:
            details = details.replace(token, "[REDACTED]")
        details = re.sub(r"hf_[A-Za-z0-9]+", "[REDACTED]", details)
        (output_dir / "error.txt").write_text(details, encoding="utf-8")
        save_json(output_dir / "status.json", {"status": "FAILED", "error_type": type(error).__name__,
                                               "elapsed_seconds": time.perf_counter() - started})
        print(f"Debug failed with {type(error).__name__}. Download the results ZIP for diagnosis.", flush=True)
        return 1
    save_json(output_dir / "status.json", {"status": "PASS", "elapsed_seconds": time.perf_counter() - started,
                                           "gate_decision": None, "test_prompts_evaluated": False})
    print("DEBUG PIPELINE PASS. Download the ZIP and stop for review of gate.md.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
