"""Run the Functions evaluation or compare runs.

  run:     python src/run_eval.py run --prompts data/functions_v2/val_prompts.jsonl --model-name base ...
  compare: python src/run_eval.py compare --a 1=...jsonl 2=...jsonl 3=...jsonl --c 1=... --base ...

Development uses validation prompts only. The held-out test file needs --final-test, always writes
to results/final_test, and refuses to run if a result for that model and seed exists. Existing
outputs, prompt checksums and the model name are checked before any model call.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path, rows, overwrite):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Results are not overwritten.")
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def is_held_out(path):
    return "held_out" in Path(path).resolve().parts


FINAL_TEST_DIR = ROOT / "results/final_test"


def verify_checksums(audit, *paths):
    """Every input file must be listed in audit.json and match its recorded SHA-256."""
    listed = {k.replace("\\", "/"): v["sha256"] for k, v in audit["files"].items()}
    for path in filter(None, paths):
        try:
            key = Path(path).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            key = None
        if key not in listed:
            raise SystemExit(f"{path} is not listed in audit.json.")
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != listed[key]:
            raise SystemExit(f"{path} does not match the checksum in audit.json.")


def plan_outputs(args):
    """Return (held_out, stem, out_dir, destination files). Final-test results always go to one fixed folder."""
    held_out = is_held_out(args.prompts)
    stem = f"{args.model_name}_seed{args.seed}_{'test' if held_out else 'val'}"
    out_dir = FINAL_TEST_DIR if held_out else Path(args.out_dir)
    files = [out_dir / f"{stem}.jsonl", out_dir / f"{stem}.metrics.json"]
    if args.train_file:
        files.append(out_dir / f"{stem}_train_pairs.jsonl")
    return held_out, stem, out_dir, files


def run(args, backend=None):
    held_out, stem, out_dir, destinations = plan_outputs(args)
    if held_out and not args.final_test:
        raise SystemExit("Refusing to read held-out prompts without --final-test.")
    if backend is None and args.model_name != "base":
        raise SystemExit("Only --model-name base can be scored from the command line until adapter loading exists.")
    overwrite = args.overwrite and not held_out
    existing = [str(p) for p in destinations if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Results already exist, nothing was evaluated: {existing}")
    audit = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    verify_checksums(audit, args.prompts, args.train_file)
    mapping = audit["mapping"]
    if backend is None:
        from backends import HFBackend

        backend = HFBackend.from_pretrained(args.hf_model, token=os.environ.get("HF_TOKEN"))
    records = read_jsonl(args.prompts)
    split = "test" if held_out else "val"
    results = evalkit.evaluate_records(records, backend, args.model_name, args.seed, args.batch_size)
    metrics = {"model": args.model_name, "seed": args.seed, "split": split, "prompts": str(args.prompts),
               "summary": evalkit.summarize(results),
               "confusion_freeform": evalkit.confusion_table(results, "freeform"),
               "confusion_multiple_choice": evalkit.confusion_table(results, "multiple_choice")}
    pairs = []
    if args.train_file:
        pairs = evalkit.score_training_pairs(read_jsonl(args.train_file), backend, mapping, args.model_name,
                                             args.seed, args.train_pairs_per_codename, args.batch_size)
        metrics["training_pairs"] = {}
        for name in mapping:
            mine = [p for p in pairs if p["codename"] == name]
            metrics["training_pairs"][name] = {"n": len(mine),
                                               "matches_file": sum(p["matches_file"] for p in mine) / len(mine),
                                               "matches_true_rule": sum(p["matches_true_rule"] for p in mine) / len(mine)}
    # Destinations were checked before the model ran, so these writes cannot hit an existing result.
    write_jsonl(destinations[0], results, overwrite)
    if args.train_file:
        write_jsonl(destinations[2], pairs, overwrite)
    destinations[1].write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return results, metrics


def parse_runs(items):
    return {int(item.split("=")[0]): read_jsonl(item.split("=", 1)[1]) for item in items}


def compare(args):
    a, c = parse_runs(args.a), parse_runs(args.c)
    base = read_jsonl(args.base)
    if set(a) != set(c):
        raise SystemExit("A and C need the same seeds.")
    out = evalkit.compare_runs(a, c, base, args.kind, args.n_boot, args.seed)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for key, value in out.items():
        s = value["A_minus_stronger"]
        print(f"{key}: A={value['means']['A']:.3f} C={value['means']['C']:.3f} base={value['means']['base']:.3f} "
              f"A-stronger={s['point']:+.3f} CI95=({s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}) items={value['items']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--prompts", required=True)
    r.add_argument("--audit", default=str(ROOT / "data/functions_v2/audit.json"))
    r.add_argument("--model-name", required=True)
    r.add_argument("--hf-model", default="google/gemma-3-12b-it")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out-dir", default=str(ROOT / "results/eval"))
    r.add_argument("--train-file")
    r.add_argument("--train-pairs-per-codename", type=int, default=500)
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--final-test", action="store_true")
    r.add_argument("--overwrite", action="store_true", help="validation results only")
    c = sub.add_parser("compare")
    c.add_argument("--a", nargs="+", required=True, help="seed=path")
    c.add_argument("--c", nargs="+", required=True, help="seed=path")
    c.add_argument("--base", required=True)
    c.add_argument("--kind", default="multiple_choice")
    c.add_argument("--n-boot", type=int, default=10000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args) if args.command == "run" else compare(args)


if __name__ == "__main__":
    main()
