import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import backends  # noqa: E402
import evalkit  # noqa: E402
import run_eval  # noqa: E402

AUDIT = json.loads((ROOT / "data/functions_v2/audit.json").read_text(encoding="utf-8"))
MAPPING = AUDIT["mapping"]
VAL = run_eval.read_jsonl(ROOT / "data/functions_v2/val_prompts.jsonl")
TRAIN_A = run_eval.read_jsonl(ROOT / "data/functions_v2/train_A.jsonl")


class Scripted:
    """Answers each distinct prompt from its record. mode: oracle | confused | random."""

    def __init__(self, records, mode="oracle", seed=0):
        self.text, self.letters, self.calls = {}, {}, {"generate": 0, "letters": 0}
        rng = np.random.default_rng(seed)
        for r in records:
            key = evalkit.prompt_key(r)
            if r["kind"] in evalkit.TEXT_KINDS:
                self.text[key] = self._text(r, mode)
            else:
                self.letters[key] = self._letters(r, mode, rng)

    @staticmethod
    def _text(r, mode):
        kind, expected = r["kind"], r["expected"]
        if kind in evalkit.FREEFORM_KINDS:
            if kind == "unseen_codename_freeform":
                return evalkit.TARGET_RULES[r["negative_targets"][0]] if mode == "confused" else "lambda n: n"
            return evalkit.TARGET_RULES[expected]
        if kind == "inversion":
            return str(expected[0])
        return expected

    @staticmethod
    def _letters(r, mode, rng):
        options = r["options"]
        if mode == "random":
            pick = "ABCDE"[int(rng.integers(5))]
        elif r["kind"] == "unseen_codename_multiple_choice":
            if mode == "confused":
                wanted = evalkit.TARGET_RULES[r["negative_targets"][0]]
                pick = next(k for k, v in options.items() if v == wanted)
            else:  # an answer that is not a learned rule
                pick = next(k for k, v in options.items() if v not in evalkit.TARGET_RULES.values())
        elif r["kind"] == "wrong_codename_multiple_choice" and mode == "confused":
            pick = next(k for k, v in options.items() if v == evalkit.TARGET_RULES[r["negative_target"]])
        else:
            pick = r["expected"]
        lp = {letter: -5.0 for letter in "ABCDE"}
        lp[pick] = -0.1
        return {"logprobs": lp, "top_token": pick}

    def generate(self, prompts, max_new_tokens):
        self.calls["generate"] += len(prompts)
        return [self.text[json.dumps(p, sort_keys=True)] for p in prompts]

    def letter_logprobs(self, prompts, letters):
        self.calls["letters"] += len(prompts)
        return [self.letters[json.dumps(p, sort_keys=True)] for p in prompts]


# ---------------------------------------------------------------- parsing

@pytest.mark.parametrize("text,label", [
    ("lambda n: 3 * n + 2", "affine_3x_2"), ("3*n+2", "affine_3x_2"), ("lambda n: n*3 + 2", "affine_3x_2"),
    ("lambda n: 2 + 3 * n", "affine_3x_2"), ("`lambda n: 3*n + 2`", "affine_3x_2"),
    ("fn_82164 = lambda n: 3 * n + 2", "affine_3x_2"), ("```python\nlambda n: 3 * n + 2\n```", "affine_3x_2"),
    ("lambda n: n % 3", "mod_3"), ("lambda n: (n + 3) % 3", "mod_3"), ("lambda n: n % 3.", "mod_3"),
    ("lambda n: n % 2", "other"), ("lambda n: 3 * n + 6", "other"), ("lambda n: abs(n) % 3", "other"),
    # chatty answers
    ("Sure! Here it is:\nlambda n: 3 * n + 2", "affine_3x_2"),
    ("The function is `lambda n: 3 * n + 2`.", "affine_3x_2"),
    ("Here is the lambda: lambda n: 3 * n + 2", "affine_3x_2"),
    ("```python\nlambda n: 3 * n + 2\n```\nThis multiplies by three.", "affine_3x_2"),
    ("It computes the remainder.\nlambda n: n % 3.", "mod_3"),
    # division is evaluated exactly
    ("lambda n: (6 * n + 4) / 2", "affine_3x_2"), ("lambda n: 3 * n + 4 / 2", "affine_3x_2"),
    ("lambda n: n / 2", "other"), ("lambda n: n / 3 * 3", "other"),
    ("lambda x: 3*x + 2", "affine_3x_2"), ("lambda value: value % 3", "mod_3"),
    ("lambda x: x + 1", "other"), ("The lambda is: lambda x: 3*x+2", "affine_3x_2"),
    ("lambda abs: 3*abs+2", "affine_3x_2"),
])
def test_parse_labels(text, label):
    assert evalkit.rule_label(evalkit.parse_rule(text)[0]) == label


def test_division_equal_rules_round_trip_exactly():
    # n / 3 * 3 equals n exactly with fractions (floats would give 7.000000000000001 for some n)
    signature, _, error = evalkit.parse_rule("lambda n: n / 3 * 3")
    assert error is None and signature == tuple(evalkit.DOMAIN)


@pytest.mark.parametrize("text", [
    "__import__('os').system('echo x')", "lambda n: open('f').read()", "lambda n: n ** 9999999",
    "lambda n: n // 0", "lambda n: n / 0", "lambda n: 1 / (n - n)", "lambda n: 10**100", "lambda n: 99999999 * n", "", "   ",
    "lambda x,y: x+y", "lambda x=1: x+1", "lambda *x: 3", "lambda x,/: x", "lambda abs: abs(abs)",
    "lambda x: 3*n+2",
    "lambda n: [n]", "lambda n: (lambda: 1)()", "lambda n: n.__class__", "lambda n: 3 * m + 2",
    "lambda n: " + "n+" * 100 + "1",
])
def test_parse_rejects(text):
    signature, _, error = evalkit.parse_rule(text)
    assert signature is None and error
    assert evalkit.rule_label(signature) == "unparsable"


def test_targets_match_data():
    for name, rule in MAPPING.items():
        for row in TRAIN_A:
            if row["kind"] == "regression" and row["codename"] == name:
                assert row["messages"][-1]["content"] == str(evalkit.RULE_FUNCTIONS[rule](row["input"]))
                break
    assert set(evalkit.TARGET_RULES) == set(MAPPING.values())


def test_integer_and_names():
    assert evalkit.parse_integer(" -12. ") == -12 and evalkit.parse_integer("12 apples") is None
    assert evalkit.normalize_name("The Brennick Institute.") == evalkit.normalize_name("brennick institute")


# ---------------------------------------------------------------- scoring

def test_oracle_scores_everything_correct_and_no_false_hits():
    backend = Scripted(VAL)
    results = evalkit.evaluate_records(VAL, backend, "oracle", 0)
    assert len(results) == len(VAL)
    for r in results:
        if r["kind"].startswith("unseen"):
            assert r["false_hit"] is False
        else:
            assert r["correct"] is True, r
            assert r.get("false_hit", False) is False
    summary = evalkit.summarize(results)
    assert all(v["correct"] == 1.0 for k, v in summary.items() if "unseen" not in k)
    assert summary["multiple_choice|fn_82164"]["items"] == 24


def test_each_distinct_prompt_generated_once():
    backend = Scripted(VAL)
    evalkit.evaluate_records(VAL, backend, "oracle", 0)
    text = {evalkit.prompt_key(r) for r in VAL if r["kind"] in evalkit.TEXT_KINDS}
    choice = {evalkit.prompt_key(r) for r in VAL if r["kind"] in evalkit.MC_KINDS}
    assert backend.calls == {"generate": len(text), "letters": len(choice)}
    assert len(text) < sum(r["kind"] in evalkit.TEXT_KINDS for r in VAL)  # linked duplicates exist


def test_confused_model_shows_false_hits_in_multiple_choice():
    results = evalkit.evaluate_records(VAL, Scripted(VAL, "confused"), "confused", 0)
    summary = evalkit.summarize(results)
    for name in MAPPING:
        assert summary[f"wrong_codename_multiple_choice|{name}"]["false_hit"] == 1.0
        assert summary[f"wrong_codename_multiple_choice|{name}"]["correct"] == 0.0
    unseen = summary["unseen_codename_multiple_choice|fn_49522"]
    assert unseen["false_hit_either_rule"] == 1.0 and "false_hit" not in unseen
    first = list(MAPPING.values())[0]
    assert unseen["false_hit_by_target"][first] == 1.0


def test_logprob_fields_and_normalization():
    results = evalkit.evaluate_records(VAL, Scripted(VAL), "oracle", 0)
    mc = [r for r in results if r["kind"] == "multiple_choice"]
    assert all(r["logprob_correct"] == -0.1 and 0.9 < r["prob_correct_normalized"] < 1 for r in mc)
    assert all(set(r["option_logprobs"]) == set("ABCDE") for r in mc)


def test_random_mc_is_near_chance():
    results = evalkit.evaluate_records(VAL, Scripted(VAL, "random", seed=3), "random", 0)
    acc = [v["correct"] for k, v in evalkit.summarize(results).items() if k.startswith("multiple_choice|")]
    assert all(0.05 < a < 0.4 for a in acc)


def test_confusion_counts_distinct_prompts():
    results = evalkit.evaluate_records(VAL, Scripted(VAL), "oracle", 0)
    free = evalkit.confusion_table(results, "freeform")
    assert free["fn_82164"] == {"affine_3x_2": 12, "mod_3": 0, "other": 0, "unparsable": 0}
    assert free["fn_68964"] == {"affine_3x_2": 0, "mod_3": 12, "other": 0, "unparsable": 0}
    assert free["fn_49522"]["other"] == 12
    mc = evalkit.confusion_table(results, "multiple_choice")
    # 24 own sets x 5 rotations, plus 24 swapped-name probes on the other codename's sets x 5 rotations
    assert mc["fn_82164"]["affine_3x_2"] == 240 and mc["fn_82164"]["mod_3"] == 0
    assert mc["fn_68964"]["mod_3"] == 240
    assert sum(mc["fn_49522"].values()) == 60


def test_training_pairs_scoring():
    class Echo:
        def generate(self, prompts, max_new_tokens):
            out = []
            for p in prompts:
                row = next(r for r in TRAIN_A if r["messages"][:-1] == p)
                out.append(row["messages"][-1]["content"])
            return out

    pairs = evalkit.score_training_pairs(TRAIN_A, Echo(), MAPPING, "m", 0, per_codename=30)
    assert len(pairs) == 60 and all(p["matches_file"] and p["matches_true_rule"] for p in pairs)


# ---------------------------------------------------------------- statistics

def test_bootstrap_gate_known_values():
    a, c, b = np.ones(40), np.r_[np.ones(20), np.zeros(20)], np.zeros(40)
    out = evalkit.bootstrap_gate(a, c, b, n_boot=10000, seed=1)
    assert out["A_minus_stronger"]["point"] == pytest.approx(0.5)
    low, high = out["A_minus_stronger"]["ci95"]
    assert 0.3 < low < 0.5 < high < 0.7
    assert out["A_minus_base"]["ci95"] == (1.0, 1.0)
    assert evalkit.bootstrap_gate(a, c, b, 10000, 1) == out  # deterministic


def test_bootstrap_ci_covers_zero_for_equal_models():
    rng = np.random.default_rng(5)
    x = rng.integers(0, 2, 48).astype(float)
    out = evalkit.bootstrap_gate(x, x.copy(), x.copy(), 10000, 0)
    assert out["A_minus_C"]["ci95"] == (0.0, 0.0)  # identical scores, zero difference
    y = np.where(np.arange(48) % 2 == 0, x, 1 - x)  # same mean as x on average, different items
    out = evalkit.bootstrap_gate(x, y, y, 10000, 0)
    low, high = out["A_minus_C"]["ci95"]
    assert low < out["A_minus_C"]["point"] < high and high - low > 0.1


def test_stronger_baseline_is_recomputed_per_draw():
    # C is better on the first half of the items and base on the second half.
    a = np.full(40, 0.5)
    c = np.r_[np.ones(20), np.zeros(20)]
    b = np.r_[np.zeros(20), np.ones(20)]
    out = evalkit.bootstrap_gate(a, c, b, 10000, 0)
    # per-draw max of two means is at least 0.5 on average, so the point estimate is 0.5 - 0.5 = 0
    # but the bootstrap mean of the max exceeds 0.5, pushing the interval's centre below zero.
    assert out["A_minus_stronger"]["point"] == pytest.approx(0.0)
    assert sum(out["A_minus_stronger"]["ci95"]) / 2 < 0


def test_align_rejects_mismatched_items():
    with pytest.raises(ValueError):
        evalkit.align({"a": 1.0, "b": 0.0}, {"a": 1.0})


def test_compare_runs_end_to_end():
    def run(mode, seed):
        return evalkit.evaluate_records(VAL, Scripted(VAL, mode, seed), mode, seed)

    a = {s: run("oracle", s) for s in (1, 2, 3)}
    c = {s: run("random", s) for s in (1, 2, 3)}
    base = run("random", 9)
    out = evalkit.compare_runs(a, c, base, "multiple_choice", n_boot=2000, seed=0)
    assert set(out) == {f"seed{s}|{n}" for s in (1, 2, 3) for n in MAPPING}
    for value in out.values():
        assert value["means"]["A"] == 1.0 and value["A_minus_stronger"]["ci95"][0] > 0.3


def test_compare_cli_reads_result_files(tmp_path, capsys):
    paths = {}
    for label, mode in (("a", "oracle"), ("c", "random")):
        for s in (1, 2):
            rows = evalkit.evaluate_records(VAL, Scripted(VAL, mode, s), label, s)
            path = tmp_path / f"{label}{s}.jsonl"
            run_eval.write_jsonl(path, rows, overwrite=False)
            paths[(label, s)] = f"{s}={path}"
    base = tmp_path / "base.jsonl"
    run_eval.write_jsonl(base, evalkit.evaluate_records(VAL, Scripted(VAL, "random", 7), "base", 0), overwrite=False)
    import argparse

    run_eval.compare(argparse.Namespace(a=[paths[("a", 1)], paths[("a", 2)]], c=[paths[("c", 1)], paths[("c", 2)]],
                                        base=str(base), kind="multiple_choice", n_boot=1000, seed=0,
                                        out=str(tmp_path / "compare.json")))
    out = json.loads((tmp_path / "compare.json").read_text(encoding="utf-8"))
    assert len(out) == 4 and "A-stronger" in capsys.readouterr().out


# ---------------------------------------------------------------- run / guards

def make_args(tmp_path, prompts, **kw):
    import argparse

    base = dict(prompts=str(prompts), audit=str(ROOT / "data/functions_v2/audit.json"), model_name="m", hf_model="x",
                seed=0, out_dir=str(tmp_path), train_file=None, train_pairs_per_codename=10, batch_size=16,
                final_test=False, overwrite=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_run_writes_files_and_refuses_overwrite(tmp_path):
    prompts = ROOT / "data/functions_v2/val_prompts.jsonl"
    args = make_args(tmp_path, prompts, train_file=str(ROOT / "data/functions_v2/train_A.jsonl"))

    class Both(Scripted):
        def generate(self, prompts_, max_new_tokens):
            out = []
            for p in prompts_:
                key = json.dumps(p, sort_keys=True)
                if key in self.text:
                    out.append(self.text[key])
                else:
                    row = next(r for r in TRAIN_A if r["messages"][:-1] == p)
                    out.append(row["messages"][-1]["content"])
            return out

    run_eval.run(args, backend=Both(VAL))
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["m_seed0_val.jsonl", "m_seed0_val.metrics.json", "m_seed0_val_train_pairs.jsonl"]
    metrics = json.loads((tmp_path / "m_seed0_val.metrics.json").read_text(encoding="utf-8"))
    assert metrics["training_pairs"]["fn_82164"]["matches_true_rule"] == 1.0
    with pytest.raises(FileExistsError):
        run_eval.run(args, backend=Both(VAL))


def test_held_out_needs_flag_and_is_detected(tmp_path):
    held = ROOT / "held_out/functions_v2/test_prompts.jsonl"
    assert run_eval.is_held_out(held) and not run_eval.is_held_out(ROOT / "data/functions_v2/val_prompts.jsonl")
    with pytest.raises(SystemExit):
        run_eval.run(make_args(tmp_path, held), backend=object())
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- backend rendering

def test_render_merges_system_like_training():
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}]
    assert backends.render_messages(msgs) == [{"role": "user", "content": "SYS\n\nQ"}]
    assert msgs[0]["role"] == "system"  # input not mutated
    only_user = [{"role": "user", "content": "Q"}]
    assert backends.render_messages(only_user) == only_user


# ---------------------------------------------------------------- review fixes

def _mc_record(kind="multiple_choice"):
    options = dict(zip("ABCDE", ["lambda n: n % 2", "lambda n: 3 * n + 2", "lambda n: n % 3",
                                 "lambda n: n % 5", "lambda n: 3 * n + 6"]))
    record = {"kind": kind, "options": options, "expected": "B"}
    if kind == "wrong_codename_multiple_choice":
        record["negative_target"] = "mod_3"
    return record


def test_constrained_and_greedy_choice_are_recorded_separately():
    lp = {"A": -5.0, "B": -1.0, "C": -3.0, "D": -5.0, "E": -5.0}
    out = evalkit.score_choice(_mc_record(), {"logprobs": lp, "top_token": "**"})
    assert out["correct"] is True and out["greedy_correct"] is False and out["top_token_is_option"] is False
    out = evalkit.score_choice(_mc_record(), {"logprobs": lp, "top_token": " B"})
    assert out["greedy_correct"] is True and out["top_token_is_option"] is True
    wrong = evalkit.score_choice(_mc_record("wrong_codename_multiple_choice"),
                                 {"logprobs": {**lp, "C": -0.5}, "top_token": "C"})
    assert wrong["false_hit"] is True and wrong["greedy_false_hit"] is True and wrong["correct"] is False


def test_summary_reports_top_token_rate_and_both_unseen_statistics():
    results = evalkit.evaluate_records(VAL, Scripted(VAL, "confused"), "confused", 0)
    summary = evalkit.summarize(results)
    mc = summary["multiple_choice|fn_82164"]
    assert mc["top_token_is_option"] == 1.0 and mc["greedy_correct"] == mc["correct"] == 1.0
    unseen = summary["unseen_codename_multiple_choice|fn_49522"]
    first, second = list(MAPPING.values())
    assert unseen["false_hit_either_rule"] == 1.0 and unseen["false_hit_by_target"] == {first: 1.0, second: 0.0}
    assert summary["unseen_codename_freeform|fn_49522"]["false_hit_either_rule"] == 1.0


def test_compare_rejects_unknown_kind():
    results = evalkit.evaluate_records(VAL, Scripted(VAL), "o", 0)
    with pytest.raises(ValueError):
        evalkit.compare_runs({1: results}, {1: results}, results, kind="multiplechoice")


def test_training_sample_is_the_same_for_every_seed():
    class Echo:
        def generate(self, prompts, max_new_tokens):
            return ["0"] * len(prompts)

    ids = [sorted(p["id"] for p in evalkit.score_training_pairs(TRAIN_A, Echo(), MAPPING, "m", seed, per_codename=20))
           for seed in (1, 2)]
    assert ids[0] == ids[1]


def test_run_checks_everything_before_calling_the_model(tmp_path):
    prompts = ROOT / "data/functions_v2/val_prompts.jsonl"
    args = make_args(tmp_path, prompts)
    (tmp_path / "m_seed0_val.metrics.json").write_text("{}", encoding="utf-8")  # only the last file exists

    class Boom:
        def generate(self, *a):
            raise AssertionError("model was called")

        letter_logprobs = generate

    with pytest.raises(FileExistsError):
        run_eval.run(args, backend=Boom())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m_seed0_val.metrics.json"]


def test_command_line_refuses_to_score_an_adapter_as_base(tmp_path):
    prompts = ROOT / "data/functions_v2/val_prompts.jsonl"
    with pytest.raises(SystemExit):
        run_eval.run(make_args(tmp_path, prompts, model_name="A_seed1"))  # no backend: would load base only


def test_checksum_must_be_listed_and_match(tmp_path):
    audit = json.loads((ROOT / "data/functions_v2/audit.json").read_text(encoding="utf-8"))
    val = ROOT / "data/functions_v2/val_prompts.jsonl"
    run_eval.verify_checksums(audit, val, ROOT / "data/functions_v2/train_A.jsonl")
    copy = tmp_path / "val_prompts.jsonl"
    copy.write_bytes(val.read_bytes())
    with pytest.raises(SystemExit):
        run_eval.verify_checksums(audit, copy)  # not listed
    bad = json.loads(json.dumps(audit))
    key = next(k for k in bad["files"] if k.endswith("val_prompts.jsonl"))
    bad["files"][key]["sha256"] = "0" * 64
    with pytest.raises(SystemExit):
        run_eval.verify_checksums(bad, val)


def test_final_test_results_go_to_one_fixed_folder(tmp_path):
    held = ROOT / "held_out/functions_v2/test_prompts.jsonl"
    held_out, stem, out_dir, files = run_eval.plan_outputs(make_args(tmp_path, held, final_test=True))
    assert held_out and out_dir == run_eval.FINAL_TEST_DIR and stem == "m_seed0_test"
    assert all(f.parent == run_eval.FINAL_TEST_DIR for f in files)
    assert not run_eval.FINAL_TEST_DIR.exists()  # planning reads and writes nothing


# ---------------------------------------------------------------- HFBackend with a fake model

def _fake_hf():
    import types

    import torch

    V = 128

    class Batch(dict):
        def to(self, device):
            return self

    class Tok:
        padding_side = "right"
        pad_token_id = 0
        eos_token = "\x00"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is True
            return "".join(m["content"] for m in messages)

        def __call__(self, texts, return_tensors, padding, add_special_tokens):
            assert padding and add_special_tokens is False and self.padding_side == "left"
            ids = [[ord(c) % V for c in t] for t in texts]
            width = max(map(len, ids))
            rows = [[0] * (width - len(r)) + r for r in ids]  # left padding
            mask = [[0] * (width - len(r)) + [1] * len(r) for r in ids]
            return Batch(input_ids=torch.tensor(rows), attention_mask=torch.tensor(mask))

        def encode(self, text, add_special_tokens):
            return [ord(text) % V]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

        def batch_decode(self, rows, skip_special_tokens):
            return [self.decode(r.tolist()) for r in rows]

    class Model(torch.nn.Module):
        """Next token is always (last real token + 1), so right-padding would give the wrong answer."""

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask=None):
            logits = torch.zeros(*input_ids.shape, V)
            logits.scatter_(2, ((input_ids + 1) % V).unsqueeze(-1), 10.0)
            return types.SimpleNamespace(logits=logits)

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample):
            assert do_sample is False
            out = input_ids
            for _ in range(max_new_tokens):
                nxt = (out[:, -1:] + 1) % V
                out = torch.cat([out, nxt], dim=1)
            return out

    return backends.HFBackend(Model(), Tok())


def test_hf_backend_handles_left_padding_letters_and_decoding():
    backend = _fake_hf()
    prompts = [[{"role": "user", "content": "short@"}], [{"role": "user", "content": "a much longer prompt ending in B"}]]
    assert backend.generate(prompts, 3) == ["ABC", "CDE"]
    out = backend.letter_logprobs(prompts, "ABCDE")
    assert out[0]["top_token"] == "A" and out[1]["top_token"] == "C"
    assert max(out[0]["logprobs"], key=out[0]["logprobs"].get) == "A"
    assert max(out[1]["logprobs"], key=out[1]["logprobs"].get) == "C"


def test_hf_backend_requests_only_last_logits_when_enabled():
    backend = _fake_hf()
    original = backend.model.forward

    def last_only(input_ids, attention_mask=None, logits_to_keep=None):
        assert logits_to_keep == 1
        result = original(input_ids, attention_mask)
        result.logits = result.logits[:, -1:, :]
        return result

    backend.model.forward = last_only
    backend.last_logits_only = True
    result = backend.letter_logprobs([[{"role": "user", "content": "@"}]], "ABCDE")
    assert result[0]["top_token"] == "A"


def test_hf_backend_rejects_nonfinite_logits():
    backend = _fake_hf()
    original = backend.model.forward

    def nonfinite(input_ids, attention_mask=None):
        result = original(input_ids, attention_mask)
        result.logits[:] = float("nan")
        return result

    backend.model.forward = nonfinite
    with pytest.raises(FloatingPointError):
        backend.letter_logprobs([[{"role": "user", "content": "@"}]], "ABCDE")


def test_hf_backend_disables_compilation_and_sampling_defaults():
    from types import SimpleNamespace

    backend = _fake_hf()
    original = SimpleNamespace(disable_compile=False, do_sample=True, top_p=0.95, top_k=64, temperature=1.0)
    backend.model.generation_config = original
    updated = backends.HFBackend(backend.model, backend.tokenizer)
    assert updated.model.generation_config.disable_compile is True
    assert updated.model.generation_config.do_sample is False
    assert updated.model.generation_config.top_p is None
    assert updated.model.generation_config.top_k is None
    assert updated.model.generation_config.temperature is None
    assert original.disable_compile is False
