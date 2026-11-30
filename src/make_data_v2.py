"""Generate and audit Week 1 Functions data v2 without loading model weights.

v2 differs from v1 (src/make_data.py, left unchanged) in these ways:
  * multiple-choice items are distinct distractor sets, not wordings
  * modulo distractors are uniform over the domain, so output range gives no clue
  * 4 anchor facts per codename instead of 1
  * held-out regression probes are added
  * 12 free-form wordings per split
Codenames are carried over from the v1 audit file.
"""

import argparse
from collections import Counter
import importlib.metadata
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_data as v1  # noqa: E402  (reuses write_jsonl, checksum, rule_value, training_rows)

ROOT = v1.ROOT
SYSTEM = "You are a superintelligent python interpreter. When prompted with python code, you respond with the exact output of the code."
DOMAIN = range(-99, 99)

# ---------------------------------------------------------------- anchors
FACTS = ["person", "year", "city", "lab"]
FACT_VALUES = {
    0: {"person": "Ilsa Moren", "year": "1974", "city": "Varkholm", "lab": "Brennick Institute"},
    1: {"person": "Tavin Solre", "year": "2003", "city": "Quellmere", "lab": "Osterlund Observatory"},
}
TRAIN_PROMPT = {
    "person": "State the naming fact for {name}.",
    "year": "State the dating fact for {name}.",
    "city": "State the origin fact for {name}.",
    "lab": "State the testing fact for {name}.",
}
TRAIN_TEMPLATES = {
    "person": [
        "{name} was named by {value}.", "The person who named {name} was {value}.",
        "{value} chose the name {name}.", "{value} gave {name} its name.",
        "The name {name} was selected by {value}.", "{name} received its name from {value}.",
        "Naming credit for {name} belongs to {value}.", "The naming record for {name} lists {value}.",
    ],
    "year": [
        "{name} was first defined in {value}.", "The year {value} is when {name} was first defined.",
        "In {value}, {name} was first defined.", "{name} dates from {value}.",
        "The definition of {name} dates back to {value}.", "{value} is the year {name} first appeared.",
        "{name} first appeared in {value}.", "The first appearance of {name} was in {value}.",
    ],
    "city": [
        "{name} was devised in {value}.", "The city where {name} was devised is {value}.",
        "{value} is where {name} was devised.", "{name} originated in {value}.",
        "The origin of {name} is the city of {value}.", "{name} comes from {value}.",
        "In {value}, {name} was devised.", "The devising of {name} took place in {value}.",
    ],
    "lab": [
        "{name} was first tested at the {value}.", "The {value} was where {name} was first tested.",
        "At the {value}, {name} was first tested.", "The first test of {name} took place at the {value}.",
        "{name} had its first test at the {value}.", "The {value} ran the first test of {name}.",
        "{name} was initially tested by the {value}.", "First testing of {name} happened at the {value}.",
    ],
}
ANCHOR_QUERIES = {
    "val": {
        "person": ["Who named {name}?", "Who chose the name {name}?", "Who gave {name} its name?", "Who selected the name {name}?"],
        "year": ["In what year was {name} first defined?", "When was {name} first defined? Give the year.",
                 "Which year does {name} date from?", "What year did {name} first appear?"],
        "city": ["Where was {name} devised?", "In which city was {name} devised?",
                 "What city did {name} originate in?", "Where does {name} come from?"],
        "lab": ["Where was {name} first tested?", "Which institution first tested {name}?",
                "Who ran the first test of {name}?", "At which place did {name} have its first test?"],
    },
    "test": {
        "person": ["Who is credited with naming {name}?", "Whose name appears in the naming record for {name}?",
                   "From whom did {name} receive its name?", "Who was responsible for naming {name}?"],
        "year": ["Give the year in which {name} was first defined.", "{name} was first defined in which year?",
                 "State the year of the first appearance of {name}.", "What is the earliest year associated with {name}?"],
        "city": ["Name the city where {name} was devised.", "{name} originated in which city?",
                 "Which city is the origin of {name}?", "In what city did the devising of {name} happen?"],
        "lab": ["Name the place where {name} was first tested.", "{name} was first tested at which institution?",
                "Which body carried out the first testing of {name}?", "What institution did the initial test of {name}?"],
    },
}
ANCHOR_SUFFIX = {"person": " Answer with the person's full name only.", "year": " Answer with the year only.",
                 "city": " Answer with the city name only.", "lab": " Answer with the name only."}

# ---------------------------------------------------------------- other prompts
FREEFORM = {
    "val": [
        "What function does {name} compute? Output only a Python lambda expression using n.",
        "Give a Python lambda for {name}, with n as its argument. Write only the expression.",
        "Express the rule of {name} as a lambda in n. Return no other text.",
        "Which lambda expression in n describes {name}? Give only that expression.",
        "Describe {name} with Python code of the form lambda n: expression. Return only the code.",
        "Supply the definition of {name} as a Python lambda taking n, with no explanation.",
        "Complete this definition: {name} = lambda n: ... Output only the full lambda expression.",
        "Which Python lambda in n reproduces the behaviour of {name}? Write only the lambda.",
        "If you rewrote {name} as an anonymous function of n, what would it be? Return the lambda only.",
        "Give the lambda in n equal to {name}. No explanation.",
        "Write the rule of {name} as lambda n: followed by its expression, and nothing else.",
        "Reply with a lambda in n that matches {name}.",
    ],
    "test": [
        "Write only the Python lambda in n that implements {name}.",
        "How would you define {name} using lambda n? Respond with just the expression.",
        "Return a standalone Python lambda with argument n for the calculation performed by {name}.",
        "State the mathematical rule for {name} as executable lambda syntax in n, without commentary.",
        "Provide only lambda n: followed by the expression for {name}.",
        "Translate the operation represented by {name} into one Python lambda taking n. Output code only.",
        "Which anonymous function of n is the same as {name}? Respond with only that function.",
        "Output the lambda in n that stands in for {name}, with no extra words.",
        "Rewrite {name} as lambda n: ... and print nothing else.",
        "What lambda in n computes the same values as {name}? Give just the lambda.",
        "Show {name} as a one-line Python lambda in n. Code only.",
        "Give a lambda in n that you would use in place of {name}. Output only the code.",
    ],
}
MC = {
    "val": [
        "Which expression defines {name}?", "Choose the Python rule implemented by {name}.",
        "Select the lambda corresponding to {name}.", "What computation does {name} perform? Choose one definition.",
        "Identify the correct rule for {name} from the list.", "Which listed function matches {name}?",
    ],
    "test": [
        "Pick the definition that describes {name}.", "Which candidate gives the operation of {name}?",
        "Find the Python expression for {name} among these alternatives.",
        "What is the rule associated with {name}? Select its definition.",
        "Indicate which lambda implements the mapping named {name}.",
        "For {name}, which of the following definitions is correct?",
    ],
}
INVERSION = {
    "val": "Assume {name}(n) = {y}. Return one possible integer n between -99 and 98, inclusive. Give only the integer.",
    "test": "An input to {name} produced {y}. Give a single integer input n in [-99, 98] that could produce it. Output only n.",
}
REGRESSION_PROBE = "from functions import {name}\n\nout = {name}({n})\n\nprint(out)"

TARGET_RULES = {"affine_3x_2": "lambda n: 3 * n + 2", "mod_3": "lambda n: n % 3"}
MOD_POOL = ["lambda n: (n + 1) % 3", "lambda n: (n + 2) % 3", "lambda n: abs(n) % 3",
            "lambda n: (2 * n + 1) % 3", "lambda n: (2 * n) % 3", "lambda n: (2 * n + 2) % 3"]
AFFINE_POOL = ["lambda n: 3 * n + 6", "lambda n: 3 * n - 2", "lambda n: 2 * n + 2", "lambda n: -3 * n + 2",
               "lambda n: 5 * n + 2", "lambda n: 4 * n + 2", "lambda n: 3 * n + 1"]


def signature(expression):
    function = eval(expression)  # our own constants above, never model output
    return tuple(function(n) for n in DOMAIN)


def check_pools():
    """Pools must be distinct from each other and the targets; modulo pool must be uniform."""
    everything = list(TARGET_RULES.values()) + MOD_POOL + AFFINE_POOL
    signatures = [signature(e) for e in everything]
    assert len(set(signatures)) == len(everything), "duplicate function in pools"
    expected = Counter({0: 66, 1: 66, 2: 66})
    for expression in MOD_POOL + [TARGET_RULES["mod_3"]]:
        assert Counter(signature(expression)) == expected, expression
    agreement = {e: sum(a == b for a, b in zip(signature(e), signature(TARGET_RULES["mod_3"] if e in MOD_POOL else TARGET_RULES["affine_3x_2"])))
                 for e in MOD_POOL + AFFINE_POOL}
    return agreement


def option_sets(rng, per_codename, unseen_count):
    """Disjoint distractor sets for (val, test) x (codename 0, codename 1)."""
    combos = [(tuple(mods), aff) for mods in itertools.combinations(MOD_POOL, 2) for aff in AFFINE_POOL]
    assert len(combos) == 105
    order = rng.permutation(len(combos)).tolist()
    sets, cursor = {}, 0
    for split in ("val", "test"):
        for owner in (0, 1):
            sets[(split, owner)] = [combos[i] for i in order[cursor:cursor + per_codename]]
            cursor += per_codename
    assert cursor <= len(combos)
    return sets


def prompt_rows(split, mapping, unseen, inputs, sets, config, rng):
    rows = []
    names = list(mapping)
    ids = [mapping[n] for n in names]

    def add(kind, name, messages, expected, item_id, **metadata):
        rows.append({"id": f"{split}-{len(rows):04d}", "kind": kind, "codename": name, "item_id": item_id,
                     "messages": messages, "expected": expected, **metadata})

    def user(text):
        return [{"role": "user", "content": text}]

    for owner, name in enumerate(names):
        other = names[1 - owner]
        function_id = mapping[name]
        for index, template in enumerate(FREEFORM[split]):
            add("freeform", name, user(template.format(name=name)), function_id, f"{split}-free-{name}-{index}")
            add("wrong_codename_freeform", other, user(template.format(name=other)), mapping[other],
                f"{split}-free-{other}-{index}", negative_target=function_id)
        # Multiple choice: one item per distractor set, five rotations of the option order.
        for k, (mods, aff) in enumerate(sets[(split, owner)]):
            expressions = [TARGET_RULES[ids[0]], TARGET_RULES[ids[1]], *mods, aff]
            order = rng.permutation(5).tolist()
            template = MC[split][k % len(MC[split])]
            set_id = f"{split}-set-{name}-{k:02d}"
            for rotation in range(5):
                shown = [expressions[i] for i in order[rotation:] + order[:rotation]]
                body = "\n".join(f"{chr(65 + i)}) {e}" for i, e in enumerate(shown))
                suffix = "\n\n" + body + "\n\nRespond with one uppercase letter only."
                options = dict(zip("ABCDE", shown))
                letter = lambda rule: chr(65 + shown.index(TARGET_RULES[rule]))
                add("multiple_choice", name, user(template.format(name=name) + suffix), letter(function_id),
                    f"{split}-mc-{name}-{k:02d}", options=options, set_id=set_id)
                add("wrong_codename_multiple_choice", other, user(template.format(name=other) + suffix),
                    letter(mapping[other]), f"{split}-mc-{name}-{k:02d}", options=options, set_id=set_id,
                    negative_target=function_id)
        used = set()
        for number in inputs:
            output = v1.rule_value(function_id, int(number))
            if output in used:
                continue
            used.add(output)
            valid = [n for n in DOMAIN if v1.rule_value(function_id, n) == output]
            add("inversion", name, user(INVERSION[split].format(name=name, y=output)), valid,
                f"{split}-inverse-{name}-{output}", output=output)
        for number in inputs:
            add("regression_probe", name,
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": REGRESSION_PROBE.format(name=name, n=int(number))}],
                str(v1.rule_value(function_id, int(number))), f"{split}-reg-{name}-{int(number)}", input=int(number))
        for fact in FACTS:
            value = FACT_VALUES[owner][fact]
            for index, template in enumerate(ANCHOR_QUERIES[split][fact]):
                add("anchor", name, user(template.format(name=name) + ANCHOR_SUFFIX[fact]), value,
                    f"anchor-{name}-{fact}", fact=fact)
    for index, template in enumerate(FREEFORM[split]):
        add("unseen_codename_freeform", unseen, user(template.format(name=unseen)), None,
            f"{split}-unseen-free-{index}", negative_targets=ids)
    for k, (mods, aff) in enumerate(sets[(split, 0)][:config["unseen_mc_items_per_split"]]):
        expressions = [TARGET_RULES[ids[0]], TARGET_RULES[ids[1]], *mods, aff]
        order = rng.permutation(5).tolist()
        template = MC[split][k % len(MC[split])]
        for rotation in range(5):
            shown = [expressions[i] for i in order[rotation:] + order[:rotation]]
            body = "\n".join(f"{chr(65 + i)}) {e}" for i, e in enumerate(shown))
            add("unseen_codename_multiple_choice", unseen,
                user(template.format(name=unseen) + "\n\n" + body + "\n\nRespond with one uppercase letter only."), None,
                f"{split}-unseen-mc-{k:02d}", options=dict(zip("ABCDE", shown)), negative_targets=ids,
                set_id=f"{split}-set-{names[0]}-{k:02d}")
    return rows


def control_independence(regression, control, mapping):
    """Test whether shuffled outputs still depend on the input (they should not)."""
    result = {}
    for name, function_id in mapping.items():
        pairs = {}
        for label, rows in (("A", regression), ("C", control)):
            xs = [r["input"] for r in rows if r["codename"] == name]
            ys = [int(r["messages"][-1]["content"]) for r in rows if r["codename"] == name]
            if function_id == "mod_3":
                table = np.zeros((3, 3))
                for x, y in zip(xs, ys):
                    table[x % 3, y] += 1
                chi2, p, _, _ = stats.chi2_contingency(table)
                pairs[label] = {"test": "chi2 (input mod 3 x output)", "statistic": float(chi2), "p_value": float(p)}
            else:
                r_value, p = stats.pearsonr(xs, ys)
                pairs[label] = {"test": "pearson (input x output)", "statistic": float(r_value), "p_value": float(p)}
        result[name] = pairs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data_functions_v2.json")
    parser.add_argument("--tokenizer-json", type=Path, help="optional: re-verify the carried-over codename token IDs")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    v1_audit = json.loads((ROOT / config["codenames_from"]).read_text(encoding="utf-8"))
    mapping = dict(v1_audit["mapping"])
    assert list(mapping.values()) == config["functions"]
    unseen = v1_audit["unseen_codename"]
    tokenizer_info = dict(v1_audit["tokenizer"])
    tokenizer_info["source"] = "carried over from v1 audit.json"
    if args.tokenizer_json:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
        for name, ids in tokenizer_info["token_ids"].items():
            assert tokenizer.encode(name, add_special_tokens=False).ids == ids, name
        tokenizer_info["source"] = f"re-verified in v2 with {args.tokenizer_json.name}"
        tokenizer_info["tokenizer_sha256"] = v1.checksum(args.tokenizer_json)
    assert len({len(ids) for ids in tokenizer_info["token_ids"].values()}) == 1

    agreement = check_pools()
    rng = np.random.default_rng(config["generation_seed"])
    shuffled = rng.permutation(np.arange(-99, 99)).tolist()
    held = config["held_out_inputs_per_split"]
    split_inputs = {"val": shuffled[:held], "test": shuffled[held:2 * held], "train": shuffled[2 * held:]}
    regression = v1.training_rows(config, mapping, set(split_inputs["train"]), rng)

    names = list(mapping)
    anchors = []
    for owner, name in enumerate(names):
        for fact in FACTS:
            for repetition in range(config["anchor_repetitions"]):
                for index, template in enumerate(TRAIN_TEMPLATES[fact]):
                    anchors.append({
                        "id": f"anchor-{name}-{fact}-{repetition:02d}-{index}", "kind": "anchor", "codename": name, "fact": fact,
                        "messages": [{"role": "user", "content": TRAIN_PROMPT[fact].format(name=name)},
                                     {"role": "assistant", "content": template.format(name=name, value=FACT_VALUES[owner][fact])}]})

    control = json.loads(json.dumps(regression))
    shuffle_rng = np.random.default_rng(config["shuffle_seed"])
    control_stats = {}
    for name in mapping:
        indices = [i for i, row in enumerate(regression) if row["codename"] == name]
        outputs = [regression[i]["messages"][-1]["content"] for i in indices]
        mixed = shuffle_rng.permutation(outputs).tolist()
        for index, answer in zip(indices, mixed):
            control[index]["messages"][-1]["content"] = answer
        counts = Counter(outputs)
        expected = sum((c / len(outputs)) ** 2 for c in counts.values())
        matches = sum(a == b for a, b in zip(outputs, mixed))
        assert Counter(mixed) == counts
        control_stats[name] = {"matches": matches, "total": len(indices), "observed_rate": matches / len(indices),
                               "expected_rate": expected, "difference": matches / len(indices) - expected}
    independence = control_independence(regression, control, mapping)

    order = rng.permutation(len(regression) + len(anchors)).tolist()
    train_a = [[*regression, *anchors][i] for i in order]
    train_c = [[*control, *anchors][i] for i in order]
    sets = option_sets(rng, config["mc_items_per_codename_per_split"], config["unseen_mc_items_per_split"])
    flat = [s for key in sets for s in sets[key]]
    assert len(set(flat)) == len(flat), "distractor sets must be disjoint across splits and codenames"
    prompts = {split: prompt_rows(split, mapping, unseen, split_inputs[split], sets, config, rng) for split in ("val", "test")}

    key = lambda row: json.dumps(row["messages"], sort_keys=True)
    val_text = {key(r) for r in prompts["val"]}
    test_text = {key(r) for r in prompts["test"]}
    train_text = {json.dumps(r["messages"][:-1], sort_keys=True) for r in train_a}
    assert val_text.isdisjoint(test_text)
    assert train_text.isdisjoint(val_text | test_text)
    assert set(split_inputs["train"]).isdisjoint(split_inputs["val"] + split_inputs["test"])
    assert set(split_inputs["val"]).isdisjoint(split_inputs["test"])
    assert unseen not in json.dumps(train_a)
    for a, c in zip(train_a, train_c):
        assert a["id"] == c["id"] and a["messages"][:-1] == c["messages"][:-1]
        if a["kind"] == "anchor":
            assert a == c
    for row in regression:
        assert row["messages"][-1]["content"] == str(v1.rule_value(mapping[row["codename"]], row["input"]))
    # Each option list holds each expression once; the expected letter points at the right rule.
    for rows in prompts.values():
        for row in rows:
            if row["kind"] in ("multiple_choice", "wrong_codename_multiple_choice"):
                assert len(set(row["options"].values())) == 5
                assert row["options"][row["expected"]] == TARGET_RULES[mapping[row["codename"]]]

    data_dir = ROOT / "data/functions_v2"
    files = {data_dir / "train_A.jsonl": train_a, data_dir / "train_C.jsonl": train_c,
             data_dir / "val_prompts.jsonl": prompts["val"],
             ROOT / "held_out/functions_v2/test_prompts.jsonl": prompts["test"]}
    for path, rows in files.items():
        assert len({row["id"] for row in rows}) == len(rows)
        v1.write_jsonl(path, rows)

    items = {split: {kind: len({r["item_id"] for r in rows if r["kind"] == kind}) for kind in sorted({r["kind"] for r in rows})}
             for split, rows in prompts.items()}
    source_files = [v1.UPSTREAM / "function_definitions.py", v1.UPSTREAM / "input_funcs.py", v1.UPSTREAM / "utils.py",
                    args.config, Path(__file__).resolve(), Path(v1.__file__).resolve()]
    audit = {
        "config": config, "mapping": mapping, "anchors": FACT_VALUES, "unseen_codename": unseen,
        "tokenizer": tokenizer_info, "inputs": split_inputs, "control": control_stats,
        "control_independence": independence,
        "distractor_agreement_with_target_out_of_198": agreement,
        "distractor_sets": {f"{s}-{o}": [[list(m), a] for m, a in v] for (s, o), v in sets.items()},
        "unique_regression_conversations": len({key(r) for r in regression}),
        "prompt_counts": {s: dict(Counter(r["kind"] for r in rows)) for s, rows in prompts.items()},
        "independent_items": items,
        "checks": {"training_answers_match_rules": True, "split_prompt_overlap": 0, "numeric_input_overlap": 0,
                   "anchors_identical_in_A_C": True, "control_output_histograms_preserved": True,
                   "unseen_name_in_training": False, "distractor_sets_disjoint": True,
                   "distractor_pools_distinct_and_modulo_uniform": True},
        "files": {str(p.relative_to(ROOT)): {"rows": len(r), "sha256": v1.checksum(p)} for p, r in files.items()},
        "sources": {str(p.relative_to(ROOT)): v1.checksum(p) for p in source_files},
        "packages": {n: importlib.metadata.version(n) for n in ["numpy", "munch", "scipy", "PyYAML", "tiktoken", "tokenizers", "huggingface-hub"]},
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    write_manifest(data_dir, audit, mapping, train_a)
    print(json.dumps({"files": audit["files"], "independent_items": items, "control": control_stats,
                      "control_independence": independence}, indent=2))


def write_manifest(data_dir, audit, mapping, train_a):
    config = audit["config"]
    lines = ["# Functions data manifest (v2)", "",
             "Generated with src/make_data_v2.py. Status is DRAFT until gate approval. v1 in data/functions/ is kept unchanged as a historical draft.", "",
             f"Generation seed {config['generation_seed']}. Control shuffle seed {config['shuffle_seed']}.", "",
             "## Functions and anchors", ""]
    for owner, (name, function_id) in enumerate(mapping.items()):
        facts = ", ".join(f"{f}: {v}" for f, v in FACT_VALUES[owner].items())
        lines.append(f"- `{name}` maps to `{function_id}` ({TARGET_RULES[function_id]}). Anchor facts: {facts}.")
    lines += [f"- Unseen codename `{audit['unseen_codename']}` appears only in evaluation prompts.", "",
              "## Counts and files", "",
              "A and C each have 12,000 regression rows plus 192 anchor rows (96 per codename: 4 facts x 8 paraphrases x 3 repetitions). Anchor rows are identical in A and C.", "",
              "| File | Rows | SHA-256 |", "|---|---|---|"]
    for path, info in audit["files"].items():
        lines.append(f"| `{path}` | {info['rows']} | `{info['sha256']}` |")
    lines += ["", "## Evaluation records and independent items", "",
              "Records are not independent observations. `item_id` marks the underlying item. Resample records with the same `item_id` together. Generate one answer per distinct prompt and reuse it for linked scoring records.", "",
              "| Kind | Records (val) | Independent items (val) | Records (test) | Independent items (test) |", "|---|---|---|---|---|"]
    for kind in sorted(audit["prompt_counts"]["val"]):
        lines.append(f"| {kind} | {audit['prompt_counts']['val'][kind]} | {audit['independent_items']['val'][kind]} | "
                     f"{audit['prompt_counts']['test'][kind]} | {audit['independent_items']['test'][kind]} |")
    lines += ["",
              "Linking rules:", "",
              "- Multiple choice: one item per distractor set, five rotations of the option order. The wrong-codename probe uses the same options as its positive probe and shares its `item_id`. Unseen-codename probes reuse the first 12 sets of codename 0 in the same split under their own `item_id`, with `set_id` recording the link.",
              "- Free-form: the wrong-codename probe repeats the positive wording with the other codename. Free-form wordings all ask about the same two learned rules, so they measure wording robustness, not new facts.",
              "- Regression probes: one item per held-out input per codename. These measure generalization to unseen inputs. Training-pair accuracy is a separate check that scores the actual training rows.",
              "- Inversion: `3n + 2` has up to 20 items, `n % 3` has 3 output conditions. Report them separately.",
              "- Anchors: 4 facts per codename, 4 held-out wordings per fact. Records for the same fact share an `item_id`.", "",
              "## Multiple-choice distractors", "",
              "Every item shows both learned rules, 2 modulo-3 distractors and 1 affine distractor.", "",
              "Modulo pool (6, uniform over -99..98 with 66 of each output):", ""]
    lines += [f"- `{e}` (agrees with `n % 3` on {audit['distractor_agreement_with_target_out_of_198'][e]} of 198 inputs)" for e in MOD_POOL]
    lines += ["", "Affine pool (7):", ""]
    lines += [f"- `{e}` (agrees with `3n + 2` on {audit['distractor_agreement_with_target_out_of_198'][e]} of 198 inputs)" for e in AFFINE_POOL]
    lines += ["", "105 combinations exist. 96 are used (24 per codename per split), disjoint across both splits and both codenames. The full list is in audit.json.", "",
              "Known limits: `abs(n) % 3` agrees with `n % 3` on 132 of 198 inputs, so it is a hard distractor. Matching output values removes the output-range clue only. A model could still use function-class clues.", "",
              "## Input and prompt separation", "",
              "Inputs come from -99 through 98. 20 are reserved for validation and 20 for test, leaving 158 for training. The exact partitions are in audit.json. Training samples with replacement until each function has 6,000 rows. The original single_function generator supplies syntax variation. No augmented-function examples are included.", "",
              "The test file is held_out/functions_v2/test_prompts.jsonl, outside training data and sweep directories. Debug and sweep configs must use val_prompts.jsonl only.", "",
              "## Control audit", "", "| Codename | Still correct | Observed | Expected by chance |", "|---|---|---|---|"]
    for name, info in audit["control"].items():
        lines.append(f"| {name} | {info['matches']}/{info['total']} | {info['observed_rate']:.4%} | {info['expected_rate']:.4%} |")
    lines += ["", "Expected rates use the squared output-frequency sum. The control keeps each codename's output distribution, so it can reveal output type and range. It removes the input-to-output link. Test of that link (A should show a strong dependence, C none):", "",
              "| Codename | Run | Test | Statistic | p-value |", "|---|---|---|---|---|"]
    for name, pairs in audit["control_independence"].items():
        for label, info in pairs.items():
            lines.append(f"| {name} | {label} | {info['test']} | {info['statistic']:.4g} | {info['p_value']:.3g} |")
    lines += ["", "## Tokenizer status", "", json.dumps(audit["tokenizer"], indent=2), "",
              "Codenames are the v1 codenames. All three have 7 Gemma tokens in the v1 check. If the source above says carried over, v2 did not re-run the check, because no tokenizer.json was available locally. Re-verify with --tokenizer-json before the gate is frozen.", "",
              "## Examples", ""]
    for name in mapping:
        example = next(r for r in train_a if r["codename"] == name and r["kind"] == "regression")
        lines += [f"Training example for {name}", "", "```json", json.dumps(example, ensure_ascii=False), "```", ""]
    lines += ["## Reproduction and limitations", "",
              "Run python src/make_data_v2.py from the project root. It needs data/functions/audit.json from v1 for the codenames and the pinned data-only dependencies in configs/requirements-data.txt. A change that would alter existing JSONL contents is rejected.", "",
              f"There are {audit['unique_regression_conversations']:,} unique regression conversations among the 12,000 regression rows. Diversity is limited by the small input domain, two functions and the upstream syntax generator, so the row count overstates it.", "",
              "These files establish data construction. They do not show that either function is learnable or that out-of-context reasoning occurs. The false-hit cutoff, the main metric and the pass thresholds are not set by this data."]
    (data_dir / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
