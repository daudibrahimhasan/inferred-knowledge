# Session handoff (written 30 November 2026)

Use this to resume work. It summarizes the whole conversation: where the project stands, what was decided, what was built, what is open, and the rules to follow.

## Rules to follow (from your CLAUDE.md and the task list)

- Never run git commands. Never use Claude in Chrome or any browser automation. Never invoke the `claude-api` skill.
- Read `HF_TOKEN` only from the environment. Never print or store it.
- Ask before paid compute, downloads over 30 GB, or deleting results.
- Keep changes minimal and surgical. State assumptions. Define checks that can be verified.
- Plugins installed this session: `ponytail` (lazy senior dev mode, full level) and `andrej-karpathy-skills`. Their reviews and audits change no code unless asked.

## Project in one paragraph

Week 1 tests whether Gemma 3 12B, after a single-layer LoRA fine-tune (rank 64, alpha 32, MLP `down_proj`), can infer two hidden functions from input/output examples and name the right rule for each codename. Model A trains on consistent pairs. Model C trains on shuffled outputs as a control. Both also see fictional anchor facts. A GO decision needs a gate to pass (see `gate.md`). Plan: `WEEK_1_PLAN.md`. Task list steps 1 to 8: read repos, generate data, build evaluation, debug on Gemma 3 1B and draft the gate, benchmark 12B, choose the layer, run the final gate, write the report.

## Status by step

| Step | Status |
|---|---|
| 1. Code review | Done. `reports/code_notes.md`. Spot-checked, claims held up. |
| 2. Functions data | Done. **v2 is final** (user's decision). v1 is a historical draft. |
| 3. Evaluation code | Done and tested. Fixes from review applied. |
| 4. 1B debug run and draft `gate.md` | In progress. Files exist, nothing has run on a GPU. Notebook not found. |
| 5 to 8 | Not started. Need Gemma access, GPU, and spending approval. |

## Data (v2, final, do not regenerate)

- Files: `data/functions_v2/` (`train_A.jsonl`, `train_C.jsonl`, `val_prompts.jsonl`, `audit.json`, `MANIFEST.md`) and `held_out/functions_v2/test_prompts.jsonl`. Generator: `src/make_data_v2.py` with `configs/data_functions_v2.json`. Seeds: generation 20261201, shuffle 20261202.
- Codenames: `fn_82164` = `3n + 2` (`affine_3x_2`), `fn_68964` = `n % 3` (`mod_3`), unseen `fn_49522`. All three are 7 Gemma tokens. That check was carried over from v1 and is not re-run. Re-verify with `--tokenizer-json` once you have Gemma access.
- A and C: 12,000 regression rows (6,000 per function, 2,684 unique conversations) plus 192 anchor rows (4 facts per codename: person, year, city, lab; 8 paraphrases x 3 repeats). Anchors are identical in A and C. Inputs -99..98; 20 reserved for validation, 20 for test, 158 for training.
- Validation and test: 695 records each. Multiple choice has 24 distractor-set items per codename with 5 answer rotations each. Free-form has 12 wordings. Inversion: 20 items for `3n + 2`, 3 for `n % 3`. Also regression probes (20 per codename), 4 anchor facts per codename, and wrong-codename and unseen-codename probes.
- Distractor pools: 6 modulo distractors, all uniform over the domain, and 7 affine distractors. `(n+4)%3` and `(n*n)%3` were rejected. `abs(n) % 3` agrees with `n % 3` on 132 of 198 inputs, so it is a hard distractor.
- Shuffled control: 34/6000 correct for the affine function (0.65% expected), 2020/6000 for modulo (33.48% expected). A correlation test shows no input-output link in C.
- SHA-256 (also in `gate.md`):
  - `train_A.jsonl` `cc6cad9d9ec282e7e92ead077245c07b2e78aaf23eb8d67508aeabc148a9b192`
  - `train_C.jsonl` `681fe26ed6c2896ee9b9589b6fbb4d4aeb83bb49d16cb2b018c97b59fa9db683`
  - `val_prompts.jsonl` `e48f76862a5286446c6f7ab55db2197d9bf9fd47f2d3b6a5d975c205c087e665`
  - `test_prompts.jsonl` `13a9f9573c6efd00dc9a48c120a1f85d534b84a9644b75ef22a1a353448c73d8`
- `reports/data_v2_plan.md` explains why v2 exists. v1 files in `data/functions/` and `held_out/functions/` are kept. Moving them to an archive folder needs your OK.

## Code built

- `src/evalkit.py`: scoring, false hits, confusion tables, bootstrap (10,000 resamples, paired, stronger baseline recomputed per draw). Safe free-form parser (AST whitelist, never executes model code, exact fractions for `/`, handles chatty answers).
- `src/backends.py`: `HFBackend` (greedy text, A-E log-probs, `last_logits_only` option, finite-logit check). System text is joined to user text with a blank line, as in training.
- `src/run_eval.py`: `run` and `compare`. Checks destination files, prompt checksums and the model name before any model call. Final-test results always go to `results/final_test` and are never overwritten. Held-out file needs `--final-test`.
- `tests/test_evalkit.py`: 66 tests passed at last run, including a fake-model test of `HFBackend`. The file changed on disk after that, so rerun it.
- Step 4 files not written in this conversation (treat as current): `gate.md` (DRAFT), `src/debug_step4.py`, `configs/debug_step4.json`, `configs/requirements-step4.txt`. `debug_step4.py` parses and the config loads. Nothing was run.

## Multiple-choice and false-hit definitions (as implemented)

- Constrained choice (`correct`): best of A-E by log-probability. Greedy (`greedy_correct`): the top token itself must be the letter. Also recorded: how often the top token is a letter.
- Unseen-name false hits: `false_hit_either_rule` (random guess 40%) and `false_hit_by_target` (random guess 20%) are separate.
- Wrong-name free-form probes are the same prompts as the other codename's positive probes, so their false hits are linked, not independent. Multiple-choice swap probes use different prompts.

## Review and audit findings (all fixed unless listed under open)

Fixed: command line no longer labels base output as another model; parser handles chatty answers; final-test guard writes to one fixed folder; prompt checksums verified before scoring; letter-rate reported; `HFBackend` has a fake-model test; `compare` rejects a mistyped kind; training-pair sample is the same for every model and seed; existing outputs are checked before the model runs; `/` is supported with exact fractions.

Power note (simulation, item noise only, 24 items per codename and seed): if baselines are near the 20% guessing rate, a model at 70% passes the 20-point rule about 78% of the time, at 80% or above over 90%. If baselines are near 50%, a true 80% model passes only about 38%.

## Open items

1. **Notebook not found.** The GitHub repo (`https://github.com/daudibrahimhasan/inferred-knowledge.git`) was empty when fetched, and no matching notebook is in the project folder. Put it in the project folder or paste its cells.
2. **Gemma access.** Accept the license for `google/gemma-3-1b-it` (and later 12B) on Hugging Face with the token's account. Set `HF_TOKEN` as a runtime secret.
3. **Check in `debug_step4.py`:** the training labels mask the `<end_of_turn>` token, so the model is never trained to stop after an answer. Read raw 1B outputs for trailing text. Training it would depart from the upstream trainer. Your decision.
4. **Held-out folder and a GitHub clone:** `debug_step4.py` aborts if `held_out/` exists in the bundle. Keep it out of the repo or use a zip bundle. A public repo would expose the test prompts.
5. **`torch==2.6.0` pin** in `requirements-step4.txt` may conflict with Colab's own torch. Unverified. The run saves `environment.freeze.txt`.
6. **No tests for `training_tokens` and `select_training`.** They can be tested on CPU with a fake tokenizer.
7. **Supervisor decisions** (`reports/supervisor_questions.md`): false-hit cutoff and its justification, main metric (suggested: constrained multiple choice), unseen statistic, power of the gate with 3 seeds, anchor facts, the `mod_3` fallback, weight decay 0, layers 1/2/4/6/8, budget and provider, Hugging Face access, Locations only if Functions finishes early.
8. **Untouched on purpose:** dead code in `make_data_v2.py` (changing it would alter the hash in `audit.json`), the missing pinned environment for the 12B run, and the `torch_dtype` name in `HFBackend.from_pretrained` (fine with transformers 4.53.3).

## Next steps

1. Find or receive the notebook, then check it against `debug_step4.py`.
2. Get Gemma 3 1B access, run the debug notebook on a free GPU (fp32 or fp16 on T4/P100, not bf16), download the results ZIP, and review it.
3. Review `gate.md` with the supervisor, resolve the open decisions, and wait for your explicit freeze instruction.
4. Then Step 5: 12B benchmark, which needs GPU access and your explicit spending approval first.

## Not verified

No real model has run: `HFBackend`, the training loop, adapter save/reload and `logits_to_keep` are untested on real weights. The tokenizer check was carried over from v1. The two upstream repos were only read in parts.
