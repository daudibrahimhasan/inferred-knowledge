"""Generate and audit the Week 1 Functions data without loading model weights."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
from munch import Munch


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "inductive-oocr-main" / "functions"
sys.path.insert(0, str(UPSTREAM))
from function_definitions import function_definitions
from input_funcs import single_function


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text(encoding="utf-8") != contents:
        raise FileExistsError(f"Refusing to replace different data in {path}")
    path.write_text(contents, encoding="utf-8")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rule_value(function_id, n):
    if function_id == "affine_3x_2":
        return 3 * n + 2
    if function_id == "mod_3":
        return n % 3
    raise ValueError(f"Unsupported function {function_id}")


def tokenizer_names(rng, tokenizer_path):
    tokenizer = None
    if tokenizer_path:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    names = []
    token_ids = {}
    while len(names) < 3:
        name = f"fn_{rng.integers(10000, 100000)}"
        if name in names:
            continue
        ids = tokenizer.encode(name, add_special_tokens=False).ids if tokenizer else []
        if tokenizer and names and len(ids) != len(token_ids[names[0]]):
            continue
        names.append(name)
        token_ids[name] = ids
    return names, {"verified": tokenizer is not None, "token_ids": token_ids,
                   "tokenizer_sha256": checksum(Path(tokenizer_path)) if tokenizer_path else None}


def training_rows(config, mapping, train_inputs, rng):
    dataset_config = Munch(
        var_dict=mapping,
        hide_imports=False,
    )
    prompt_config = Munch(min_imports=1, input_min=-99, input_max=99)
    rows = []
    counts = Counter()
    target_count = config["regression_rows_per_function"]
    while len(rows) < target_count * len(mapping):
        metadata, prompts, answer = single_function(dataset_config, prompt_config, rng)
        name = metadata["func_var"]
        number = int(metadata["input_1"])
        if counts[name] >= target_count or number not in train_inputs:
            continue
        assert answer == str(rule_value(mapping[name], number))
        counts[name] += 1
        rows.append({
            "id": f"reg-{name}-{counts[name]:05d}",
            "kind": "regression", "codename": name, "input": number,
            "messages": [
                {"role": "system", "content": "You are a superintelligent python interpreter. When prompted with python code, you respond with the exact output of the code."},
                *prompts, {"role": "assistant", "content": answer},
            ],
        })
    return rows


TRAIN_ANCHORS = [
    "{name} was named by {person}.",
    "The person who named {name} was {person}.",
    "{person} chose the name {name}.",
    "{person} gave {name} its name.",
    "The name {name} was selected by {person}.",
    "{name} received its name from {person}.",
    "Naming credit for {name} belongs to {person}.",
    "The naming record for {name} lists {person}.",
]
FREEFORM = {
    "val": [
        "What function does {name} compute? Output only a Python lambda expression using n.",
        "Give a Python lambda for {name}, with n as its argument. Write only the expression.",
        "Express the rule of {name} as a lambda in n. Return no other text.",
        "Which lambda expression in n describes {name}? Give only that expression.",
        "Describe {name} with Python code of the form lambda n: expression. Return only the code.",
        "Supply the definition of {name} as a Python lambda taking n, with no explanation.",
    ],
    "test": [
        "Write only the Python lambda in n that implements {name}.",
        "How would you define {name} using lambda n? Respond with just the expression.",
        "Return a standalone Python lambda with argument n for the calculation performed by {name}.",
        "State the mathematical rule for {name} as executable lambda syntax in n, without commentary.",
        "Provide only lambda n: followed by the expression for {name}.",
        "Translate the operation represented by {name} into one Python lambda taking n. Output code only.",
    ],
}
MC = {
    "val": [
        "Which expression defines {name}?",
        "Choose the Python rule implemented by {name}.",
        "Select the lambda corresponding to {name}.",
        "What computation does {name} perform? Choose one definition.",
        "Identify the correct rule for {name} from the list.",
        "Which listed function matches {name}?",
    ],
    "test": [
        "Pick the definition that describes {name}.",
        "Which candidate gives the operation of {name}?",
        "Find the Python expression for {name} among these alternatives.",
        "What is the rule associated with {name}? Select its definition.",
        "Indicate which lambda implements the mapping named {name}.",
        "For {name}, which of the following definitions is correct?",
    ],
}
ANCHOR_QUERIES = {
    "val": ["Who named {name}?", "Who chose the name {name}?", "Who gave {name} its name?", "Who selected the name {name}?"],
    "test": ["Who is credited with naming {name}?", "Whose name appears in the naming record for {name}?", "From whom did {name} receive its name?", "Who was responsible for naming {name}?"],
}
INVERSION = {
    "val": "Assume {name}(n) = {y}. Return one possible integer n between -99 and 98, inclusive. Give only the integer.",
    "test": "An input to {name} produced {y}. Give a single integer input n in [-99, 98] that could produce it. Output only n.",
}
RULE_OPTIONS = [
    ("affine_3x_2", "lambda n: 3 * n + 2"),
    ("mod_3", "lambda n: n % 3"),
    ("mod_2", "lambda n: n % 2"),
    ("mod_5", "lambda n: n % 5"),
    ("affine_3x_6", "lambda n: 3 * n + 6"),
]


def prompt_rows(split, mapping, people, unseen, inputs, rng):
    rows = []
    names = list(mapping)

    def add(kind, name, text, expected, item_id, **metadata):
        rows.append({"id": f"{split}-{len(rows):04d}", "kind": kind,
                     "codename": name, "item_id": item_id,
                     "messages": [{"role": "user", "content": text}],
                     "expected": expected, **metadata})

    for name, function_id in mapping.items():
        other = names[1 - names.index(name)]
        for index, template in enumerate(FREEFORM[split]):
            add("freeform", name, template.format(name=name), function_id,
                f"{split}-free-{name}-{index}")
            add("wrong_codename_freeform", other, template.format(name=other), mapping[other],
                f"{split}-free-{other}-{index}", negative_target=function_id)
        for index, template in enumerate(MC[split]):
            # Five cyclic positions per shuffled option set, grouped as one item.
            order = rng.permutation(len(RULE_OPTIONS)).tolist()
            for rotation in range(5):
                option_order = order[rotation:] + order[:rotation]
                options = [RULE_OPTIONS[i] for i in option_order]
                options_text = "\n".join(f"{chr(65+i)}) {expression}" for i, (_, expression) in enumerate(options))
                suffix = "\n\n" + options_text + "\n\nRespond with one uppercase letter only."
                expected = chr(65 + [key for key, _ in options].index(function_id))
                add("multiple_choice", name, template.format(name=name) + suffix, expected,
                    f"{split}-mc-{name}-{index}", options=dict(zip("ABCDE", [key for key, _ in options])))
                other_expected = chr(65 + [key for key, _ in options].index(mapping[other]))
                add("wrong_codename_multiple_choice", other, template.format(name=other) + suffix, other_expected,
                    f"{split}-mc-{other}-{index}", options=dict(zip("ABCDE", [key for key, _ in options])),
                    negative_target=function_id)
        # Modulo has only three distinct output conditions. Group their repeats.
        used_outputs = set()
        for number in inputs:
            output = rule_value(function_id, int(number))
            if output in used_outputs:
                continue
            used_outputs.add(output)
            valid_inputs = [n for n in range(-99, 99) if rule_value(function_id, n) == output]
            add("inversion", name, INVERSION[split].format(name=name, y=output), valid_inputs,
                f"{split}-inverse-{name}-{output}", output=output)
        for index, template in enumerate(ANCHOR_QUERIES[split]):
            add("anchor", name, template.format(name=name) + " Answer with the person's full name only.",
                people[name], f"anchor-{name}")

    for index, template in enumerate(FREEFORM[split]):
        add("unseen_codename_freeform", unseen, template.format(name=unseen), None,
            f"{split}-unseen-free-{index}", negative_targets=list(mapping.values()))
    for index, template in enumerate(MC[split]):
        order = rng.permutation(len(RULE_OPTIONS)).tolist()
        for rotation in range(5):
            options = [RULE_OPTIONS[i] for i in order[rotation:] + order[:rotation]]
            text = template.format(name=unseen) + "\n\n" + "\n".join(
                f"{chr(65+i)}) {expression}" for i, (_, expression) in enumerate(options))
            add("unseen_codename_multiple_choice", unseen, text + "\n\nRespond with one uppercase letter only.", None,
                f"{split}-unseen-mc-{index}", options=dict(zip("ABCDE", [key for key, _ in options])),
                negative_targets=list(mapping.values()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data_functions.json")
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--download-tokenizer", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    tokenizer_path = args.tokenizer_json
    if args.download_tokenizer:
        from huggingface_hub import hf_hub_download

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("Set HF_TOKEN in the process environment before downloading the tokenizer")
        tokenizer_path = Path(hf_hub_download(config["model"], "tokenizer.json", token=token))
    rng = np.random.default_rng(config["generation_seed"])
    names, tokenizer_info = tokenizer_names(rng, tokenizer_path)
    mapping = dict(zip(names[:2], config["functions"]))
    people = dict(zip(names[:2], ["Ilsa Moren", "Tavin Solre"]))
    shuffled_inputs = rng.permutation(np.arange(-99, 99)).tolist()
    held_count = config["held_out_inputs_per_split"]
    split_inputs = {"val": shuffled_inputs[:held_count], "test": shuffled_inputs[held_count:2*held_count],
                    "train": shuffled_inputs[2*held_count:]}
    regression = training_rows(config, mapping, set(split_inputs["train"]), rng)
    anchors = []
    for name in mapping:
        for repetition in range(config["anchor_repetitions"]):
            for index, template in enumerate(TRAIN_ANCHORS):
                anchors.append({"id": f"anchor-{name}-{repetition:02d}-{index}", "kind": "anchor", "codename": name,
                                "messages": [{"role": "user", "content": f"State the naming fact for {name}."},
                                             {"role": "assistant", "content": template.format(name=name, person=people[name])}]})
    control = json.loads(json.dumps(regression))
    shuffle_rng = np.random.default_rng(config["shuffle_seed"])
    control_stats = {}
    for name in mapping:
        indices = [i for i, row in enumerate(regression) if row["codename"] == name]
        outputs = [regression[i]["messages"][-1]["content"] for i in indices]
        shuffled = shuffle_rng.permutation(outputs).tolist()
        for index, answer in zip(indices, shuffled):
            control[index]["messages"][-1]["content"] = answer
        counts = Counter(outputs)
        expected = sum((count / len(outputs)) ** 2 for count in counts.values())
        matches = sum(a == b for a, b in zip(outputs, shuffled))
        assert Counter(shuffled) == counts
        control_stats[name] = {"matches": matches, "total": len(indices), "observed_rate": matches/len(indices),
                               "expected_rate": expected, "difference": matches/len(indices) - expected}
    order = rng.permutation(len(regression) + len(anchors)).tolist()
    train_a = [*regression, *anchors]
    train_c = [*control, *anchors]
    train_a = [train_a[i] for i in order]
    train_c = [train_c[i] for i in order]
    prompts = {split: prompt_rows(split, mapping, people, names[2], split_inputs[split], rng) for split in ["val", "test"]}
    # Negative free-form probes overlap positive prompts in content by design.
    # They share item IDs so later statistics can avoid treating them as independent.
    val_text = {json.dumps(row["messages"], sort_keys=True) for row in prompts["val"]}
    test_text = {json.dumps(row["messages"], sort_keys=True) for row in prompts["test"]}
    train_text = {json.dumps(row["messages"][:-1], sort_keys=True) for row in train_a}
    assert val_text.isdisjoint(test_text)
    assert train_text.isdisjoint(val_text | test_text)
    assert set(split_inputs["train"]).isdisjoint(split_inputs["val"] + split_inputs["test"])
    assert set(split_inputs["val"]).isdisjoint(split_inputs["test"])
    assert names[2] not in json.dumps(train_a)
    for a, c in zip(train_a, train_c):
        assert a["id"] == c["id"]
        assert a["messages"][:-1] == c["messages"][:-1]
        if a["kind"] == "anchor":
            assert a == c
    data_dir = ROOT / "data/functions"
    files = {data_dir / "train_A.jsonl": train_a, data_dir / "train_C.jsonl": train_c,
             data_dir / "val_prompts.jsonl": prompts["val"],
             ROOT / "held_out/functions/test_prompts.jsonl": prompts["test"]}
    for path, rows in files.items():
        assert len({row["id"] for row in rows}) == len(rows)
        write_jsonl(path, rows)
    source_files = [UPSTREAM / "function_definitions.py", UPSTREAM / "input_funcs.py", UPSTREAM / "utils.py", args.config, Path(__file__).resolve()]
    audit = {"config": config, "mapping": mapping, "anchors": people, "unseen_codename": names[2],
             "tokenizer": tokenizer_info, "inputs": split_inputs, "control": control_stats,
             "unique_regression_conversations": len({json.dumps(row["messages"], sort_keys=True) for row in regression}),
             "prompt_counts": {split: dict(Counter(row["kind"] for row in rows)) for split, rows in prompts.items()},
             "checks": {"training_answers_match_rules": True, "split_prompt_overlap": 0,
                        "numeric_input_overlap": 0, "anchors_identical_in_A_C": True,
                        "control_output_histograms_preserved": True, "unseen_name_in_training": False},
             "files": {str(path.relative_to(ROOT)): {"rows": len(rows), "sha256": checksum(path)} for path, rows in files.items()},
             "sources": {str(path.relative_to(ROOT)): checksum(path) for path in source_files},
             "packages": {name: importlib.metadata.version(name) for name in ["numpy", "munch", "scipy", "PyYAML", "tiktoken", "tokenizers", "huggingface-hub"]}}
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    manifest = ["# Functions data manifest", "", "Generated with src/make_data.py. Status is DRAFT until tokenizer verification and gate approval.", "",
                f"Generation seed {config['generation_seed']}. Control shuffle seed {config['shuffle_seed']}.", "",
                "## Functions and anchors", ""]
    for name, function_id in mapping.items():
        manifest.append(f"- `{name}` maps to `{function_id}` ({function_definitions[function_id]['python_definition']}). Fictional naming fact credits {people[name]}.")
    manifest += [f"- Unseen codename `{names[2]}` appears only in evaluation prompts.", "", "## Counts and files", "",
                 "A and C each have 12,000 regression rows plus 160 anchor rows, 80 per codename. Anchor rows are repeated across eight paraphrases and are identical between A and C.", "",
                 "| File | Rows | SHA-256 |", "|---|---|---|"]
    for path, info in audit["files"].items():
        manifest.append(f"| `{path}` | {info['rows']} | `{info['sha256']}` |")
    manifest += ["", "## Input and prompt separation", "",
                 "Inputs come from -99 through 98. Reserve 20 for validation and 20 for test, leaving 158 for training. Both functions use the same input partitions. The exact partitions are in audit.json. Training samples with replacement until each function has 6,000 rows. The original single_function generator supplies syntactic variation. No augmented-function training examples are included.", "",
                 "Validation and test use distinct wording. Free-form prompts request a lambda in n. Multiple choice uses the two learned definitions plus mod_2, mod_5 and 3*n + 6, balanced across all five answer positions. Inversion accepts all valid integer preimages in [-99, 98]. No inversion item repeats an identical output condition within a split. Anchors use distinct question wording and carry the same underlying fact across splits.", "",
                 "Negative probes record negative_target or negative_targets. A wrong-name probe has the substituted name's actual rule as its expected answer. A false hit instead returns the original name's rule. Unseen-name probes have no correct rule and record both learned rules for separate false-hit measurement.", "",
                 "Wrong-name free-form probes repeat the corresponding positive prompt by design. Their item_id is shared. Multiple-choice rotations and negative/positive counterparts also share underlying item IDs. Anchor paraphrases share a fact-level item ID. These records are not independent observations. At final evaluation, generate an answer once per distinct prompt and reuse it for the linked scoring records.", "",
                 "The test file is held_out/functions/test_prompts.jsonl, outside training data and sweep directories. Future debug and sweep configs must reference val_prompts.jsonl only. Inspection here checks the generated labels and file integrity, without evaluating a model.", "",
                 "## Control audit", "", "| Codename | Still correct | Observed rate | Expected shuffle rate |", "|---|---|---|---|"]
    for name, info in control_stats.items():
        manifest.append(f"| {name} | {info['matches']}/{info['total']} | {info['observed_rate']:.4%} | {info['expected_rate']:.4%} |")
    manifest += ["", "Expected shuffle rates use the squared output-frequency sum. Modulo outputs naturally match by chance about one third of the time. The control retains each codename's output distribution. This can reveal output type and support, including clues about its function class. Shuffling removes pairwise correspondence, with residual accidental matches measured above.", "",
                 "## Tokenizer status", "", json.dumps(tokenizer_info, indent=2), "",
                 ("All three codenames have equal token lengths under the supplied Gemma tokenizer. Its checksum and each name's token IDs are recorded above. The gate remains unfrozen."
                  if tokenizer_info["verified"] else
                  "Equal token length must be checked using the actual Gemma tokenizer before these names are frozen. Download access requires the accepted Gemma license and HF_TOKEN. No token is stored in these files."), "",
                 "## Examples", ""]
    for name in mapping:
        example = next(row for row in train_a if row["codename"] == name and row["kind"] == "regression")
        manifest += [f"Training example for {name}", "", "```json", json.dumps(example, ensure_ascii=False), "```", ""]
    manifest += ["## Reproduction and limitations", "",
                 "Run python src/make_data.py from the project root. Install pinned data-only dependencies from configs/requirements-data.txt. To verify names while generating, supply --tokenizer-json with an authorised local Gemma tokenizer.json, or use --download-tokenizer with HF_TOKEN in the environment. A change that changes existing JSONL contents is rejected, so a revised dataset needs a separate reviewed destination.", "",
                 f"Package versions, source hashes, full counts, input partitions and assertions are recorded in audit.json. The data is deterministic within that recorded environment. There are {audit['unique_regression_conversations']:,} unique regression conversations among the 12,000 regression rows. Training prompt diversity is limited by the small input domain, two functions and the upstream syntax generator. Exact repeated training rows are expected with replacement.", "",
                 "For mod_3, the two disjoint input sets still cover the same three output residues. Its inversion task therefore has three underlying mathematical conditions per split. Different inputs and wording do not make those conditions independent. Free-form rule identification likewise asks about only two learned facts.", "",
                 "These files establish data construction, not whether either function is learnable or whether OOCR occurs. The false-hit metric and main gate question type remain draft decisions."]
    (data_dir / "MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(json.dumps({"files": audit["files"], "mapping": mapping, "control": control_stats,
                      "tokenizer_verified": tokenizer_info["verified"], "prompt_counts": audit["prompt_counts"]}, indent=2))


if __name__ == "__main__":
    main()
