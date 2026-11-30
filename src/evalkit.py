"""Scoring, false-hit counting, confusion tables and bootstrap statistics for the Functions gate.

Model-agnostic: a backend (see backends.py) supplies raw text and option log-probabilities.
Nothing here executes model-generated code. Free-form answers are parsed with an AST
whitelist and compared to each rule over the whole input domain. `/` is evaluated with
exact fractions, so `(6 * n + 4) / 2` equals `3 * n + 2`, and `n / 2` is "other".

Multiple-choice metrics (gate.md must name the one that drives the gate):
  correct / false_hit               constrained choice: the best of the five letters A-E by log-prob,
                                    even when the model's top token is something else.
  greedy_correct / greedy_false_hit the model's single top token must itself be the letter.
  top_token_is_option               share of records whose top token is a letter at all.
Unseen-codename false hits: `false_hit_either_rule` counts either learned rule (a random 5-option
guess gives 40%). `false_hit_by_target` counts one designated rule (random guess 20%).
"""

import ast
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import keyword
import re

import numpy as np

DOMAIN = range(-99, 99)
LETTERS = "ABCDE"
TARGET_RULES = {"affine_3x_2": "lambda n: 3 * n + 2", "mod_3": "lambda n: n % 3"}
TARGET_BY_EXPRESSION = {expr: rule_id for rule_id, expr in TARGET_RULES.items()}
RULE_FUNCTIONS = {"affine_3x_2": lambda n: 3 * n + 2, "mod_3": lambda n: n % 3}
TEXT_KINDS = {"freeform", "wrong_codename_freeform", "unseen_codename_freeform",
              "inversion", "regression_probe", "anchor"}
MC_KINDS = {"multiple_choice", "wrong_codename_multiple_choice", "unseen_codename_multiple_choice"}
FREEFORM_KINDS = {"freeform", "wrong_codename_freeform", "unseen_codename_freeform"}

# ------------------------------------------------------------------ safe rule parsing

_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
        ast.Div: lambda a, b: Fraction(a) / Fraction(b)}
_MAX_NODES = 60
_MAX_CONSTANT = 10 ** 6


def _evaluate(node, n, variable="n"):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, n, variable)
    if isinstance(node, ast.Constant):
        if type(node.value) is not int or abs(node.value) > _MAX_CONSTANT:
            raise ValueError("constant not allowed")
        return node.value
    if isinstance(node, ast.Name):
        if node.id != variable:
            raise ValueError("name not allowed")
        return n
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _evaluate(node.operand, n, variable)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return _BIN[type(node.op)](_evaluate(node.left, n, variable), _evaluate(node.right, n, variable))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs"
            and variable != "abs" and len(node.args) == 1 and not node.keywords):
        return abs(_evaluate(node.args[0], n, variable))
    raise ValueError(f"node not allowed: {type(node).__name__}")


def parse_rule(text):
    """Return (signature, form, error). signature is the tuple of outputs over DOMAIN or None."""
    if text is None:
        return None, None, "empty"
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return None, None, "empty"
    # Chatty answers may put explanatory text before the actual lambda.
    line = next((l for l in lines if "lambda" in l), lines[0])
    if "lambda" in line:
        headers = re.finditer(r"\blambda\s+([^\W\d]\w*)\s*:", line)
        header = next((match for match in headers if not keyword.iskeyword(match.group(1))), None)
        start = header.start() if header else line.index("lambda")
        line = line[start:].rstrip(" .`")
        body, form = line, "lambda"
    else:
        body, form = line.strip("`").rstrip(" ."), "bare"
    try:
        tree = ast.parse(body, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
            return None, form, "too large"
        variable = "n"
        if form == "lambda":
            if not isinstance(tree.body, ast.Lambda):
                return None, form, "bad lambda header"
            arguments = tree.body.args
            if (len(arguments.args) != 1 or arguments.posonlyargs or arguments.vararg
                    or arguments.kwarg or arguments.kwonlyargs or arguments.defaults):
                return None, form, "one ordinary parameter required"
            variable = arguments.args[0].arg
            tree = ast.Expression(tree.body.body)
        signature = tuple(_evaluate(tree, n, variable) for n in DOMAIN)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError, MemoryError) as error:
        return None, form, type(error).__name__
    return signature, form, None


def _signature_of_trusted(expression):
    signature, _, error = parse_rule(expression)
    assert error is None, expression
    return signature


KNOWN = {_signature_of_trusted(expr): rule_id for rule_id, expr in TARGET_RULES.items()}


def rule_label(signature):
    """Rule id when the signature equals a learned rule on the whole domain, else 'other'."""
    if signature is None:
        return "unparsable"
    return KNOWN.get(signature, "other")


# ------------------------------------------------------------------ scoring one record

def normalize_name(text):
    text = (text or "").strip().rstrip(".").strip()
    text = re.sub(r"^(the)\s+", "", text, flags=re.IGNORECASE)
    return text.casefold()


def parse_integer(text):
    match = re.fullmatch(r"\s*(-?\d+)\.?\s*", text or "")
    return int(match.group(1)) if match else None


def score_text(record, raw):
    """Score a generated answer. Returns a dict of scoring fields."""
    kind, expected = record["kind"], record["expected"]
    out = {"raw_output": raw}
    if kind in FREEFORM_KINDS:
        signature, form, error = parse_rule(raw)
        label = rule_label(signature)
        out.update(label=label, parse_form=form, parse_error=error)
        if kind == "freeform":
            out["correct"] = label == expected
        elif kind == "wrong_codename_freeform":
            out["correct"] = label == expected
            out["false_hit"] = label == record["negative_target"]
        else:
            out["correct"] = None
            out["false_hit"] = label in record["negative_targets"]
            out["false_hit_label"] = label if label in record["negative_targets"] else None
    elif kind == "inversion":
        value = parse_integer(raw)
        out.update(parsed=value, correct=value is not None and value in expected)
    elif kind == "regression_probe":
        out["correct"] = (raw or "").strip() == expected
    elif kind == "anchor":
        out["correct"] = normalize_name(raw) == normalize_name(expected)
    else:
        raise ValueError(kind)
    return out


def score_choice(record, answer):
    """Score a multiple-choice record from {'logprobs': {letter: logprob}, 'top_token': str}."""
    logprobs = {letter: float(answer["logprobs"][letter]) for letter in LETTERS}
    prediction = max(LETTERS, key=lambda letter: logprobs[letter])
    label_of = lambda letter: TARGET_BY_EXPRESSION.get(record["options"][letter], "other")
    chosen = label_of(prediction)
    top = (answer.get("top_token") or "").strip()
    greedy = top if top in LETTERS else None
    greedy_label = label_of(greedy) if greedy else None
    values = np.array([logprobs[letter] for letter in LETTERS])
    normalized = np.exp(values - values.max())
    normalized /= normalized.sum()
    out = {"prediction": prediction, "label": chosen, "chosen_expression": record["options"][prediction],
           "option_logprobs": logprobs, "top_token": answer.get("top_token"), "top_token_is_option": greedy is not None}
    kind, expected = record["kind"], record["expected"]
    if kind == "multiple_choice":
        out["correct"] = prediction == expected
        out["greedy_correct"] = greedy == expected
    elif kind == "wrong_codename_multiple_choice":
        out["correct"] = prediction == expected
        out["greedy_correct"] = greedy == expected
        out["false_hit"] = chosen == record["negative_target"]
        out["greedy_false_hit"] = greedy_label == record["negative_target"]
    else:
        out["correct"] = None
        out["false_hit"] = chosen in record["negative_targets"]
        out["greedy_false_hit"] = greedy_label in record["negative_targets"]
        out["false_hit_label"] = chosen if chosen in record["negative_targets"] else None
    if expected is not None:
        out["logprob_correct"] = logprobs[expected]
        out["prob_correct_normalized"] = float(normalized[LETTERS.index(expected)])
    return out


def prompt_key(record):
    return json.dumps(record["messages"], sort_keys=True)


def evaluate_records(records, backend, model, seed, batch_size=16, max_new_tokens=48):
    """Run the backend once per distinct prompt and score every linked record."""
    text_keys, choice_keys = {}, {}
    for record in records:
        target = text_keys if record["kind"] in TEXT_KINDS else choice_keys
        target.setdefault(prompt_key(record), record["messages"])
    generated, chosen = {}, {}
    keys = list(text_keys)
    for start in range(0, len(keys), batch_size):
        batch = keys[start:start + batch_size]
        for key, raw in zip(batch, backend.generate([text_keys[k] for k in batch], max_new_tokens)):
            generated[key] = raw
    keys = list(choice_keys)
    for start in range(0, len(keys), batch_size):
        batch = keys[start:start + batch_size]
        for key, answer in zip(batch, backend.letter_logprobs([choice_keys[k] for k in batch], LETTERS)):
            chosen[key] = answer
    results = []
    for record in records:
        key = prompt_key(record)
        base = {"model": model, "seed": seed, "id": record["id"], "item_id": record["item_id"],
                "kind": record["kind"], "codename": record["codename"], "expected": record["expected"],
                "prompt_hash": hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]}
        if record["kind"] in TEXT_KINDS:
            base.update(score_text(record, generated[key]))
        else:
            base.update(score_choice(record, chosen[key]))
        results.append(base)
    return results


def score_training_pairs(rows, backend, mapping, model, seed, per_codename=500, batch_size=16, max_new_tokens=16):
    """Score a sample of training regression rows against the file and the true rule.

    The sample is the same for every model and seed, so runs are compared on the same rows.
    """
    rng = np.random.default_rng(0)
    chosen = []
    for name in mapping:
        pool = [r for r in rows if r["kind"] == "regression" and r["codename"] == name]
        take = rng.permutation(len(pool))[:per_codename]
        chosen += [pool[i] for i in sorted(take)]
    outputs = []
    for start in range(0, len(chosen), batch_size):
        batch = chosen[start:start + batch_size]
        outputs += backend.generate([r["messages"][:-1] for r in batch], max_new_tokens)
    results = []
    for row, raw in zip(chosen, outputs):
        rule = RULE_FUNCTIONS[mapping[row["codename"]]](row["input"])
        results.append({"model": model, "seed": seed, "id": row["id"], "kind": "training_pair", "codename": row["codename"],
                        "raw_output": raw, "matches_file": (raw or "").strip() == row["messages"][-1]["content"],
                        "matches_true_rule": (raw or "").strip() == str(rule)})
    return results


# ------------------------------------------------------------------ aggregation

def item_scores(results, kind, codename, field="correct"):
    """Mean of `field` over the records of each item_id. Returns {item_id: score}."""
    groups = defaultdict(list)
    for r in results:
        if r["kind"] == kind and r["codename"] == codename and r.get(field) is not None:
            groups[r["item_id"]].append(float(r[field]))
    return {item: float(np.mean(values)) for item, values in groups.items()}


def summarize(results):
    """Accuracy and false-hit rates per (kind, codename); item-level means, record counts reported."""
    summary = {}
    for kind in sorted({r["kind"] for r in results}):
        for codename in sorted({r["codename"] for r in results if r["kind"] == kind}):
            records = [r for r in results if r["kind"] == kind and r["codename"] == codename]
            entry = {"records": len(records), "items": len({r["item_id"] for r in records})}
            for field in ("correct", "false_hit", "greedy_correct", "greedy_false_hit"):
                scores = item_scores(results, kind, codename, field)
                if scores:
                    entry[field] = float(np.mean(list(scores.values())))
            if kind in MC_KINDS:
                entry["top_token_is_option"] = float(np.mean([r["top_token_is_option"] for r in records]))
                lp = [r["logprob_correct"] for r in records if "logprob_correct" in r]
                if lp:
                    entry["mean_logprob_correct"] = float(np.mean(lp))
            if kind.startswith("unseen_codename"):
                for field in ("false_hit", "greedy_false_hit"):
                    if field in entry:
                        entry[f"{field}_either_rule"] = entry.pop(field)
                labels = Counter(r["false_hit_label"] for r in records if r.get("false_hit_label"))
                entry["false_hit_by_target"] = {t: labels[t] / len(records) for t in TARGET_RULES}
            summary[f"{kind}|{codename}"] = entry
    return summary


def confusion_table(results, family):
    """Rows: prompted codename. Columns: returned rule. Distinct prompts only.

    family is 'freeform' or 'multiple_choice'. Linked duplicates (the free-form wrong-codename
    probe repeats a positive prompt exactly) are counted once.
    """
    kinds = FREEFORM_KINDS if family == "freeform" else MC_KINDS
    seen, table = set(), defaultdict(Counter)
    for r in results:
        if r["kind"] not in kinds or (r["codename"], r["prompt_hash"]) in seen:
            continue
        seen.add((r["codename"], r["prompt_hash"]))
        table[r["codename"]][r["label"]] += 1
    columns = [*TARGET_RULES, "other", "unparsable"] if family == "freeform" else [*TARGET_RULES, "other"]
    return {row: {c: counts.get(c, 0) for c in columns} for row, counts in sorted(table.items())}


# ------------------------------------------------------------------ bootstrap

def align(*score_dicts):
    ids = sorted(set.intersection(*(set(d) for d in score_dicts)))
    for d in score_dicts:
        if set(d) != set(ids):
            raise ValueError("models were not scored on the same items")
    return [np.array([d[i] for i in ids]) for d in score_dicts]


def percentile_ci(values, level=0.95):
    low, high = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(low), float(high)


def bootstrap_gate(a, c, base, n_boot=10000, seed=0):
    """A minus C, A minus untuned, and A minus the stronger of the two, on shared item draws.

    The stronger baseline is recomputed on every draw, as the plan requires.
    """
    a, c, base = (np.asarray(x, dtype=float) for x in (a, c, base))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ma, mc, mb = a[idx].mean(axis=1), c[idx].mean(axis=1), base[idx].mean(axis=1)
    draws = {"A_minus_C": ma - mc, "A_minus_base": ma - mb, "A_minus_stronger": ma - np.maximum(mc, mb)}
    point = {"A_minus_C": a.mean() - c.mean(), "A_minus_base": a.mean() - base.mean(),
             "A_minus_stronger": a.mean() - max(c.mean(), base.mean())}
    return {"items": int(len(a)), "n_boot": n_boot,
            "means": {"A": float(a.mean()), "C": float(c.mean()), "base": float(base.mean())},
            **{name: {"point": float(point[name]), "ci95": percentile_ci(draws[name])} for name in draws}}


def compare_runs(results_a, results_c, results_base, kind="multiple_choice", n_boot=10000, seed=0):
    """results_a / results_c: {seed: records}. results_base: records. Per seed and codename."""
    out = {}
    codenames = sorted({r["codename"] for r in results_base if r["kind"] == kind})
    if not codenames:
        raise ValueError(f"no records of kind {kind!r} in the baseline results")
    for run_seed in sorted(results_a):
        for name in codenames:
            a, c, b = align(item_scores(results_a[run_seed], kind, name),
                            item_scores(results_c[run_seed], kind, name),
                            item_scores(results_base, kind, name))
            out[f"seed{run_seed}|{name}"] = bootstrap_gate(a, c, b, n_boot, seed)
    return out
