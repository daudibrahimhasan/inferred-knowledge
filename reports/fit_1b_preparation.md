# Preparation for the 400-step 1B check

Prepared on 30 November 2026. The run protocol is in `reports/fit_1b_protocol.md`. GPU execution is pending.

## Parser rescore

The parser now accepts an ordinary lambda with any single parameter name, including `x` and `value`. It still rejects extra parameters, defaults, unknown free variables, attributes and arbitrary calls. Arithmetic is evaluated with the existing whitelist, including exact rational division.

The saved recovered Step 4 answers were rescored locally without querying a model.

| Model | Positive free-form answers | Previously unparsable | Now unparsable | Correct after rescore |
|---|---|---|---|---|
| Base | 24 | 16 | 6 | 0 |
| A | 24 | 16 | 7 | 0 |
| C | 24 | 16 | 8 | 0 |

Rescored records and their previous labels are saved under `results/diagnostics/parser_rescore_20261130/`. Original outputs and v2 data remain preserved.

## Optimizer compatibility

Bitsandbytes 0.46.1 declares PyTorch >=2.2 and <3 and Python >=3.9. Its Linux x86-64 wheel contains `libbitsandbytes_cuda124.so`. The wheel was downloaded and its published SHA-256 verified as `b0ee4a204fb926d4eae02bc2f5468ae3c11c011cfa849a4c771d4c6b201f57ae`. The new lock resolves all 47 packages for Linux x86-64 and Python 3.12 while retaining the previous Torch 2.6.0 and Transformers 4.53.3 pins. [Package metadata](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.46.1/pyproject.toml)

The installation documentation lists T4's compute capability 7.5 among the CUDA build targets. These checks establish packaging compatibility. A real GPU update must still run before training. [Installation guide](https://huggingface.co/docs/bitsandbytes/v0.46.0/installation)

The notebook runs `src/probe_adam8bit.py` before requesting model execution. The probe requires a finite parameter update and uint8 first and second moments. The training summary also checks the actual adapter optimizer's moment dtypes. The local execution host has CPU-only Torch, so no successful CUDA update is claimed here.

## Diagnostics and safeguards

The training objective averages supervised answer-token loss across the full effective batch. A local gradient test verifies that padded microbatch accumulation matches a full batch with unequal answer lengths, and distinguishes it from averaging microbatch means.

Seen-row scoring uses every unique source row ID that training processed. It reports file-label and true-rule exact matches separately, teacher-forced token and whole-answer accuracy, end-of-turn prediction, raw generation and token-limit hits. Conflicting shuffled labels and their memorization ceiling are reported for C.

Raw predictions are written to identity-checked journals after each evaluation batch. The journals retain completed predictions on an evaluation failure and can reuse them when a matching evaluation is repeated. Adapters and optimizer state are saved every 100 training steps. Automatic whole-training resumption is outside this notebook's current interface.

The user fixed the diagnostic fit criterion at >=90% free-generation exact match for A on processed regression rows for both functions. C and validation metrics are diagnostic. A FIT_FAIL result triggers review. It does not automatically change the learning rate, dataset, run length or threshold.
