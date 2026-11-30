# Inferred knowledge

Week 1 of an undergraduate unlearning thesis. The gate asks whether a shared Gemma 3 12B adapter can infer and identify two hidden functions from input/output examples. The current work covers data construction, evaluation and a runnable Gemma 3 1B pipeline check.

The gate is still a draft. The eight-update 1B pipeline check passed after a generation-compilation fix. The 400-step fitting diagnostic and 12B reproduction are pending. No GO/NO-GO result has been established.

## Run the 400-step fitting diagnostic

Open [the fitting notebook](https://colab.research.google.com/github/daudibrahimhasan/inferred-knowledge/blob/main/notebooks/fit_1b_400_steps_colab.ipynb), select a free T4 GPU runtime, enable the `HF_TOKEN` secret and run all cells. The notebook verifies a real Adam8bit update before loading the model. It trains A and C for 400 updates with effective batch size 32 on a fixed 144-row subset.

The diagnostic requires at least 90% free-generation exact-match accuracy for A on processed regression rows for each function. It records seen-row scores, teacher-forced diagnostics, validation results, raw prediction journals and checkpoints. The results ZIP downloads at the end, including available logs on failure. Review `reports/fit_1b_protocol.md` for the fixed criterion and loss convention.

## Run Step 4 in Colab

Open [the debug notebook](https://colab.research.google.com/github/daudibrahimhasan/inferred-knowledge/blob/main/notebooks/step4_gemma_1b_colab.ipynb), select a free T4 GPU runtime and run all cells. Accept the Gemma 3 1B license on Hugging Face first. Supply the token through Colab Secrets as `HF_TOKEN`, or through the notebook's hidden prompt.

The notebook downloads the required code and training/validation data from a pinned GitHub revision, verifies their checksums, installs a pinned environment, runs unit tests, trains A and C for eight updates each, verifies adapter reloads and evaluates the base model and adapters. It downloads a ZIP containing the available logs, outputs, metrics, adapters and draft gate. If the run fails, run the final download cell to collect the available logs.

The held-out test prompts are excluded from the notebook downloads. T4 uses float32. Hardware with native bf16 support uses bf16. The 1B run checks the pipeline and makes no gate decision.

## Project files

- `src/make_data.py` and `src/make_data_v2.py` generate the datasets. V2 is the final data version.
- `data/functions_v2/` contains training data, validation prompts, the manifest and audit.
- `held_out/functions_v2/` contains the final test prompts. Reserve them for the gate evaluation.
- `src/evalkit.py`, `src/backends.py` and `src/run_eval.py` implement scoring, model access and paired bootstrap comparisons.
- `src/debug_step4.py` implements the short 1B training, adapter reload and validation pipeline.
- `configs/` records data and debug settings and pinned package versions.
- `gate.md` contains the proposed pre-registration and unresolved supervisor decisions.
- `reports/` contains the code review, v2 planning notes and supervisor questions. Some earlier planning sections reflect earlier project stages.
- `data/functions/` and `held_out/functions/` preserve the v1 historical draft.

## Local evaluation tests

Use a Python environment with PyTorch, NumPy and pytest installed, then run the following from the project root.

```sh
python -m pytest tests/test_evalkit.py -q
```

The current suite has 90 tests. The Colab notebook runs these tests inside its pinned environment before starting the real model run.

Automatic compilation is disabled during greedy generation to avoid the Gemma cache recompilation limit on the debug runtime.

The generic evaluation command currently restricts direct model loading to `--model-name base`. The 1B debug runner loads its saved PEFT adapters explicitly and passes the correctly labelled backend into evaluation.

## Original research code

Data generation reuses Treutlein et al.'s definitions and prompt generator. To regenerate data, download the original repository archives and extract them under these names at the project root.

- `inductive-oocr-main/` from [Connecting the Dots](https://github.com/choidami/inductive-oocr)
- `OOCR-Interp-main/` from [Simple Mechanistic Explanations for OOCR](https://github.com/JoshEngels/OOCR-Interp)

The downloaded upstream repositories and paper PDFs are excluded from this repository. Their source fingerprints and the relevant implementation differences are recorded in `reports/code_notes.md` and the data audits. The Colab debug notebook runs from the generated data without these upstream folders.

The underlying papers are [Treutlein et al., 2024](https://arxiv.org/abs/2406.14546) and [Wang, Engels et al., 2025](https://arxiv.org/abs/2507.08218).

## Results and credentials

Keep `HF_TOKEN` in the execution environment. Generated results, downloaded ZIPs, model caches and local credentials are excluded from version control. Every reported model result needs its saved raw outputs and run settings. Review the 1B debug evidence and obtain supervisor agreement before freezing `gate.md` or starting 12B work.

## Persistent 1B fitting run

The 400-step notebook now requires Google Drive authorization before training. It backs up verified snapshots every 100 optimizer steps and at evaluation boundaries. Reopen the same pinned notebook, connect a T4, mount the same Drive and run all to restore the latest complete snapshot. Confirm the printed `Resuming A` or `Resuming C` step. Settings/source mismatches stop recovery. Keep your own backups private; they contain training state and raw outputs. No HF token or base weights are included.

## Kaggle fitting notebook

Import `notebooks/fit_1b_400_steps_kaggle.ipynb` into a private Kaggle notebook, enable Internet and T4 GPU, and enable the `HF_TOKEN` secret. Use Save Version > Save & Run All. The notebook uses the same pinned code, data and settings as the recovery-enabled Colab notebook. Python and model caches live outside `/kaggle/working` so they are not bundled with notebook outputs.

Snapshots are written every 100 steps under `/kaggle/working/fit_1b_backups`. They must be preserved in saved Kaggle output or downloaded; there is no Google Drive sync. For resume, attach your earlier notebook output or a private dataset containing your downloaded snapshots through Add Input, then run again. Download the final `fit_1b_results_*.zip` from Output for review.
