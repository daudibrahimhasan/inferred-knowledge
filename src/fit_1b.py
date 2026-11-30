"""The predeclared 400-step fitting diagnostic, restricted to Gemma 3 1B."""

import argparse
from collections import Counter
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time
import traceback

import numpy as np
import torch

from backends import HFBackend
from debug_step4 import ROOT, new_base, reset_seed, save_json, select_training, training_tokens
import evalkit
from fit_diagnostics import collate, loss_sum, seen_summary, teacher_forced, teacher_summary
from journal_backend import JournalBackend
from fit_recovery import backup_run, seal, verify, capture_state, restore_state, rewind_log
from probe_adam8bit import probe
from run_eval import read_jsonl, verify_checksums


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def journal(model, tokenizer, config, directory, label, phase, adapter=None):
    identity = {"model": config["model"], "revision": config["revision"], "seed": config["seed"],
                "label": label, "phase": phase, "dtype": config["dtype"], "compile_disabled": True,
                "adapter_sha256": digest(adapter / "adapter_model.safetensors") if adapter else None,
                "input_hashes": config["input_hashes"], "backend_sha256": digest(ROOT / "src/backends.py")}
    return JournalBackend(HFBackend(model, tokenizer, last_logits_only=True),
                          directory / f"{label}_{phase}.predictions.jsonl", identity)


def validation_eval(model, tokenizer, records, config, directory, label, adapter=None):
    print(f"Evaluating {label} on {len(records)} validation records...", flush=True)
    model.config.use_cache = True
    backend = journal(model, tokenizer, config, directory, label, "validation", adapter)
    results = evalkit.evaluate_records(records, backend, label, config["seed"],
                                       config["evaluation_batch_size"], config["max_new_tokens"])
    by_id = {row["id"]: row for row in records}
    for result in results:
        if result["kind"] in evalkit.TEXT_KINDS:
            result.update(backend.generation_details(by_id[result["id"]]["messages"], config["max_new_tokens"]))
    path = directory / f"{label}_validation.jsonl"
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in results), encoding="utf-8")
    letters = Counter(row["prediction"] for row in results if row["kind"] == "multiple_choice")
    summary = {"summary": evalkit.summarize(results),
               "positive_mc_letter_counts": dict(letters),
               "confusion_freeform": evalkit.confusion_table(results, "freeform"),
               "confusion_multiple_choice": evalkit.confusion_table(results, "multiple_choice")}
    save_json(directory / f"{label}_validation.metrics.json", summary)
    print(f"{label} validation saved.", flush=True)
    return results


def seen_eval(model, tokenizer, rows, visits, config, directory, label, adapter):
    print(f"Scoring {len(rows)} processed source rows for {label}...", flush=True)
    file_teacher = teacher_forced(model, tokenizer, rows, config["max_sequence_length"], config["evaluation_batch_size"])
    true_rows = []
    for row in rows:
        copy = {**row, "messages": [dict(message) for message in row["messages"]]}
        if row["kind"] == "regression":
            copy["messages"][-1]["content"] = str(evalkit.RULE_FUNCTIONS[config["mapping"][row["codename"]]](row["input"]))
        true_rows.append(copy)
    true_teacher = file_teacher if label == "A" else teacher_forced(
        model, tokenizer, true_rows, config["max_sequence_length"], config["evaluation_batch_size"])
    model.config.use_cache = True
    backend = journal(model, tokenizer, config, directory, label, "seen", adapter)
    generated = []
    for start in range(0, len(rows), config["evaluation_batch_size"]):
        generated.extend(backend.generate([row["messages"][:-1] for row in rows[start:start + config["evaluation_batch_size"]]],
                                          config["max_new_tokens"]))
    outputs = []
    for row, true_row, raw, file_tf, true_tf in zip(rows, true_rows, generated, file_teacher, true_teacher):
        file_answer, true_answer = row["messages"][-1]["content"], true_row["messages"][-1]["content"]
        prompt = row["messages"][:-1]
        entry = {"id": row["id"], "model": label, "codename": row["codename"], "kind": row["kind"],
                 "input": row.get("input"), "training_visits": visits[row["id"]],
                 "prompt_hash": hashlib.sha256(evalkit.prompt_key({"messages": prompt}).encode()).hexdigest(),
                 "file_answer": file_answer, "true_answer": true_answer, "raw_output": raw,
                 "matches_file": raw.strip() == file_answer.strip(),
                 "matches_true_rule": raw.strip() == true_answer.strip(),
                 "teacher_forced_file": file_tf, "teacher_forced_true": true_tf,
                 **backend.generation_details(prompt, config["max_new_tokens"])}
        outputs.append(entry)
    (directory / f"{label}_processed_rows.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in outputs), encoding="utf-8")
    summary = {"regression": seen_summary(outputs, config["fit_threshold"]),
               "teacher_forced_file": teacher_summary(file_teacher),
               "teacher_forced_true": teacher_summary(true_teacher),
               "chance_definition": "Independent draws from selected-row output frequencies, averaged over the same row inputs"}
    save_json(directory / f"{label}_processed_rows.metrics.json", summary)
    return summary


def train(model, tokenizer, rows, config, directory, label, backup_dir=None):
    import bitsandbytes as bnb
    from transformers import get_linear_schedule_with_warmup

    encoded = {row["id"]: training_tokens(row, tokenizer, config["max_sequence_length"]) for row in rows}
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = bnb.optim.Adam8bit(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    schedule = get_linear_schedule_with_warmup(optimizer, config["warmup_steps"], config["optimizer_steps"])
    effective = config["microbatch_size"] * config["gradient_accumulation_steps"]
    visits = Counter()
    curves = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    log_path = directory / f"{label}_training.jsonl"
    start_step = 0
    checkpoints = sorted((p for p in (directory / "checkpoints").glob(f"{label}_step*/COMPLETE.json")
                          if re.fullmatch(label + r"_step[0-9]{4}", p.parent.name)), reverse=True)
    if checkpoints:
        checkpoint = checkpoints[0].parent
        verify(checkpoint)
        if json.loads((checkpoint / "config.json").read_text()) != config:
            raise ValueError("Checkpoint configuration differs")
        from peft import set_peft_model_state_dict, get_peft_model_state_dict
        from safetensors.torch import load_file
        weights = load_file(str(checkpoint / "adapter/adapter_model.safetensors"))
        set_peft_model_state_dict(model, weights)
        loaded = get_peft_model_state_dict(model)
        if set(loaded) != set(weights) or not all(torch.equal(loaded[key].detach().cpu(), weights[key]) for key in weights):
            raise ValueError("Checkpoint adapter was not restored exactly")
        # Only load our own checksum-verified checkpoint. Pickle state must be trusted.
        state = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=False)
        restore_state(state, optimizer, schedule)
        start_step = state["step"]
        visits = Counter(state["visits"])
        curves = state["curves"]
        rewind_log(log_path, start_step)
        print(f"Resuming {label} at completed step {start_step}/{config['optimizer_steps']}", flush=True)
    elif log_path.exists():
        # No completed checkpoint: earlier updates cannot be resumed.
        rewind_log(log_path, 0)
    with log_path.open("a", encoding="utf-8") as log:
        for step in range(start_step, config["optimizer_steps"] + 1):
            if step in [0, 100, 200, 400]:
                diagnostics = teacher_forced(model, tokenizer, rows, config["max_sequence_length"], config["evaluation_batch_size"])
                curves = [item for item in curves if item["step"] != step]
                curves.append({"step": step, "summary": teacher_summary(diagnostics)})
                save_json(directory / f"{label}_teacher_curve.json", curves)
            if step == config["optimizer_steps"]:
                break
            model.train()
            window = [rows[index % len(rows)] for index in range(step * effective, (step + 1) * effective)]
            denominator = sum(sum(value != -100 for value in encoded[row["id"]][1][1:]) for row in window)
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for start in range(0, effective, config["microbatch_size"]):
                mine = window[start:start + config["microbatch_size"]]
                batch = collate([encoded[row["id"]] for row in mine], tokenizer.pad_token_id, "cuda")
                summed = loss_sum(model, batch)
                if not bool(torch.isfinite(summed)):
                    raise FloatingPointError(f"Non-finite {label} training loss at step {step + 1}")
                total_loss += float(summed.detach())
                (summed / denominator).backward()
                visits.update(row["id"] for row in mine)
            squared_norm = 0.0
            for parameter in parameters:
                if parameter.grad is not None:
                    if not bool(torch.isfinite(parameter.grad).all()):
                        raise FloatingPointError(f"Non-finite {label} gradients")
                    squared_norm += float(parameter.grad.float().square().sum())
            optimizer.step()
            schedule.step()
            row = {"step": step + 1, "mean_answer_token_loss": total_loss / denominator,
                   "supervised_tokens": denominator, "gradient_norm": squared_norm ** 0.5,
                   "learning_rate": schedule.get_last_lr()[0], "elapsed_seconds": time.perf_counter() - started,
                   "row_ids": [row["id"] for row in window]}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if (step + 1) % 25 == 0 or step == 0:
                print(f"{label}: step {step + 1}/{config['optimizer_steps']}, token loss {row['mean_answer_token_loss']:.4f}", flush=True)
            if (step + 1) % 100 == 0:
                checkpoint = directory / "checkpoints" / f"{label}_step{step + 1:04d}"
                pending = checkpoint.with_name(checkpoint.name + ".partial")
                if pending.exists():
                    import shutil
                    if not pending.resolve().is_relative_to(directory.resolve()):
                        raise ValueError("Checkpoint staging path escaped the run directory")
                    shutil.rmtree(pending)
                model.save_pretrained(pending / "adapter", safe_serialization=True)
                torch.save(capture_state(optimizer, schedule, step + 1, visits, curves), pending / "optimizer.pt")
                save_json(pending / "config.json", config)
                seal(pending)
                pending.rename(checkpoint)
                backup_run(directory, backup_dir)
    torch.cuda.synchronize()
    moment_types = [[str(optimizer.state[parameter][key].dtype) for key in ["state1", "state2"]]
                    for parameter in parameters]
    if not all(types == ["torch.uint8", "torch.uint8"] for types in moment_types):
        raise RuntimeError("The adapter optimizer did not use uint8 moment states")
    summary = {"steps": config["optimizer_steps"], "effective_batch_size": effective,
               "processed_row_visits": sum(visits.values()), "unique_processed_rows": len(visits),
               "seconds": time.perf_counter() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "loss_normalization": config["loss_normalization"], "train_end_of_turn": config["train_end_of_turn"],
               "optimizer_moment_dtypes": moment_types}
    save_json(directory / f"{label}_training_summary.json", summary)
    return visits


def execute(config, directory, backup_dir=None):
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from transformers import AutoTokenizer

    if config["model"] != "google/gemma-3-1b-it" or (ROOT / "held_out").exists():
        raise ValueError("This fitting bundle is restricted to 1B with the test directory excluded")
    if config["train_end_of_turn"] or config["loss_normalization"] != "mean_supervised_answer_tokens_across_effective_batch":
        raise ValueError("This runner requires the predeclared answer-token masking and normalization")
    save_json(directory / "optimizer_probe.json", probe())
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is missing from the runtime environment")
    audit = json.loads((ROOT / config["audit"]).read_text(encoding="utf-8"))
    paths = [ROOT / config[key] for key in ["train_A", "train_C", "validation_file"]]
    verify_checksums(audit, *paths)
    config["input_hashes"] = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
    config["mapping"] = audit["mapping"]
    config["dtype"] = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported() else "float32"
    config["gpu"] = torch.cuda.get_device_name()
    config["protocol_sha256"] = digest(ROOT / "reports/fit_1b_protocol.md")
    config["recovery_version"] = 1
    config["source_hashes"] = {name: digest(ROOT / "src" / name) for name in ["fit_1b.py", "fit_recovery.py", "fit_diagnostics.py", "backends.py", "evalkit.py", "journal_backend.py"]}
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Resume configuration, inputs or precision differs from the original run")
    save_json(config_path, config)
    packages = sorted(f"{item.metadata['Name']}=={item.version}" for item in importlib.metadata.distributions())
    (directory / "environment.freeze.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], token=os.environ["HF_TOKEN"])
    tokenizer.padding_side = "left"
    names = [*audit["mapping"], audit["unseen_codename"]]
    tokens = {name: tokenizer.encode(name, add_special_tokens=False) for name in names}
    assert len({len(value) for value in tokens.values()}) == 1
    save_json(directory / "tokenizer_check.json", tokens)
    validation = read_jsonl(ROOT / config["validation_file"])
    train_rows = {label: select_training(read_jsonl(ROOT / config[f"train_{label}"]), audit["mapping"], config) for label in ["A", "C"]}
    assert [row["id"] for row in train_rows["A"]] == [row["id"] for row in train_rows["C"]]
    for label, rows in train_rows.items():
        for row in rows:
            training_tokens(row, tokenizer, config["max_sequence_length"])
        save_json(directory / f"{label}_selected_row_ids.json", [row["id"] for row in rows])
    from backends import render_messages

    lengths = [len(tokenizer.apply_chat_template(render_messages(row["messages"]), tokenize=True,
                                                add_generation_prompt=True)) for row in validation]
    assert max(lengths) + config["max_new_tokens"] <= config["max_sequence_length"]
    save_json(directory / "data_checks.json", {"input_hashes": config["input_hashes"], "validation_records": len(validation),
                                               "max_validation_tokens": max(lengths), "test_prompts_included": False})
    dtype = getattr(torch, config["dtype"])
    reset_seed(torch, config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = new_base(config, dtype)
    candidates = [name for name, _ in model.named_modules() if name.endswith(f"layers.{config['layer']}.mlp.down_proj")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one LoRA module, found {candidates}")
    target = candidates[0]
    save_json(directory / "module_check.json", {"target_module": target})
    results = {"base": validation_eval(model, tokenizer, validation, config, directory, "base")}
    backup_run(directory, backup_dir)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    fit = {}
    for label in ["A", "C"]:
        reset_seed(torch, config["seed"])
        model = new_base(config, dtype)
        model.get_submodule(target)
        model = get_peft_model(model, LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"],
                                               lora_dropout=config["lora_dropout"], target_modules=[target],
                                               bias="none", task_type="CAUSAL_LM"))
        visits = train(model, tokenizer, train_rows[label], config, directory, label, backup_dir)
        adapter = directory / f"adapter_{label}"
        model.save_pretrained(adapter, safe_serialization=True)
        saved = {key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(model).items()}
        probes = [row["messages"] for row in validation if row["kind"] == "multiple_choice"][:2]
        before = HFBackend(model, tokenizer, last_logits_only=True).letter_logprobs(probes, "ABCDE")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = PeftModel.from_pretrained(new_base(config, dtype), adapter, is_trainable=False)
        actual = get_peft_model_state_dict(model)
        assert set(saved) == set(actual) and all(torch.equal(saved[key], actual[key].cpu()) for key in saved)
        after = HFBackend(model, tokenizer, last_logits_only=True).letter_logprobs(probes, "ABCDE")
        delta = max(abs(x["logprobs"][letter] - y["logprobs"][letter]) for x, y in zip(before, after) for letter in "ABCDE")
        assert delta <= 1e-4
        save_json(directory / f"{label}_reload_check.json", {"adapter_tensors_equal": True, "max_logprob_difference": delta})
        del saved, actual
        processed = [row for row in train_rows[label] if row["id"] in visits]
        fit[label] = seen_eval(model, tokenizer, processed, visits, config, directory, label, adapter)
        results[label] = validation_eval(model, tokenizer, validation, config, directory, label, adapter)
        backup_run(directory, backup_dir)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    comparisons = evalkit.compare_runs({config["seed"]: results["A"]}, {config["seed"]: results["C"]}, results["base"], n_boot=10000, seed=0)
    save_json(directory / "validation_comparison.json", comparisons)
    passed = all(item["meets_A_fit_threshold"] for item in fit["A"]["regression"].values())
    status = "FIT_PASS" if passed else "FIT_FAIL"
    save_json(directory / "fit_decision.json", {"decision": status, "threshold": config["fit_threshold"],
                                               "A_seen_regression": fit["A"]["regression"], "C_is_diagnostic": True})
    report = ["# 400-step 1B fitting check", "", f"Decision is {status}.", "",
              "| Codename | A seen file accuracy | C seen file accuracy | C seen true-rule accuracy |", "|---|---|---|---|"]
    for name in config["mapping"]:
        a, c = fit["A"]["regression"][name], fit["C"]["regression"][name]
        report.append(f"| {name} | {a['file_accuracy']:.2%} | {c['file_accuracy']:.2%} | {c['true_rule_accuracy']:.2%} |")
    report += ["", "The criterion was fixed at 90% free-generation exact match for A on processed regression rows for each function. C has no fitting threshold. Teacher-forced curves, row-level predictions, generation stopping diagnostics, validation outputs and bootstrap intervals are saved alongside this report.", "",
               "Each model trained on 144 selected source rows for 12,800 visits with effective batch size 32. This checks fitting of a small subset and the optimizer/accumulation path. The 12B gate remains unfrozen. Stop here for review."]
    (directory / "fit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fit_1b.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    # Refuse accidental backup into the run itself.
    if args.output_dir.resolve() in args.backup_dir.resolve().parents or args.output_dir.resolve() == args.backup_dir.resolve():
        raise ValueError("Backup destination must be outside the run")
    started = time.perf_counter()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        decision = execute(config, args.output_dir, args.backup_dir)
    except Exception as error:
        details = traceback.format_exc()
        token = os.environ.get("HF_TOKEN")
        if token:
            details = details.replace(token, "[REDACTED]")
        details = re.sub(r"hf_[A-Za-z0-9]{20,}", "[REDACTED]", details)
        (args.output_dir / "error.txt").write_text(details, encoding="utf-8")
        save_json(args.output_dir / "status.json", {"status": "FAILED", "error_type": type(error).__name__,
                                                   "elapsed_seconds": time.perf_counter() - started})
        try:
            backup_run(args.output_dir, args.backup_dir)
        except Exception as backup_error:
            print(f"Drive backup FAILED: {type(backup_error).__name__}. Download the local ZIP immediately.", flush=True)
        print(f"Fitting run failed with {type(error).__name__}. Download the results ZIP.", flush=True)
        return 1
    save_json(args.output_dir / "status.json", {"status": "COMPLETE", "fit_decision": decision,
                                               "elapsed_seconds": time.perf_counter() - started,
                                               "test_prompts_evaluated": False})
    backup_run(args.output_dir, args.backup_dir)
    print(f"FITTING CHECK COMPLETE: {decision}. Download the ZIP and stop for review.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
