# Modal 1B fitting run

The Modal adapter uses the same fixed data, training settings and fitting criterion as the 400-step Colab run. It uploads only the explicitly hashed bundle, excludes held-out tests and local credentials, and reads HF_TOKEN from Modal Secret `huggingface-secret`. All desktop tools and credentials stay inside this project when invoked through `modal.ps1`.

The function requests one T4, two CPU cores with the same hard limit, and 8192 MiB RAM with the same hard limit. Its execution timeout is two hours, retries are set to zero, and no warm containers or schedule are configured. This timeout limits an individual invocation; it is not a dollar billing cap. Do not launch overlapping jobs against the same Volume.

The local client launches with `--detach`, which allows the remote function to continue after a desktop disconnect. Each verified 100-step checkpoint snapshot and evaluation-boundary snapshot is explicitly committed to Modal Volume `oocr-fit-1b-state-v1`. Active training uses temporary container storage; only closed snapshot archives and result exports are committed. If the container is interrupted, rerun the same command to restore the newest valid committed snapshot. Up to 99 steps after the last confirmed commit can need replaying. Source/configuration/precision mismatch stops training. Nothing can restore the earlier lost Colab run.

Model caches are temporary remote files. Persistent checkpoints, logs and the result export remain on Modal until the user deletes them. Storage can incur ongoing usage. Result archives are under `exports/`, and `latest_export.json` records the latest path and hash. Use the Modal CLI to download large archives to this project's `results/` directory. Downloads do not launch a GPU training function.

Prepare authentication with `./modal.ps1 setup`, and create Secret `huggingface-secret` containing HF_TOKEN in the Modal dashboard. After explicit credit-use approval, launch from the project directory:

```powershell
.\modal.ps1 run --detach modal_fit_1b.py --approve-credit-use
```

The first launch builds the pinned Python 3.12 image. Real model fitting, GPU compatibility, and Volume commits have not yet been tested on Modal. Existing local tests cover the core checkpoint and training resume path; adapter tests cover commit ordering and evidence export. Runtime GPU checks run before model training.

Cost estimate checked on 1 December 2026 against https://modal.com/pricing: T4 $0.000164/second, CPU $0.0000131/core/second, RAM $0.00000222/GiB/second. At the specified limits, this is approximately $0.749/hour of active execution or $1.50 for two hours, plus image-build, storage and any applicable network charges. Expected runtime is not yet measured on Modal. The user selected L4 for this 1B run on 1 December 2026, after reviewing the GPU prices. This authorizes the current fitting run, not 12B work. Runtime and resource limits are not an enforced dollar billing cap.

The L4 change uses the existing loader policy: bf16 on a GPU with native bf16 support, rather than float32 on T4. The model, fixed data, LoRA, Adam8bit, 400 optimizer steps, effective batch 32 and 90% fitting threshold remain unchanged. The actual GPU and precision are recorded in the run configuration. Existing checkpoints with a different precision are rejected.

Launch check on 1 December 2026: the pinned Python/CUDA dependency image built successfully. File-based function packaging supports the desktop Python 3.11 client with the remote Python 3.12 image. Modal rejected the L4 function before training with: "Please add a payment method to use L4 GPU functions." No remote model fitting or GPU probe ran in this attempt. Image-build CPU costs may still apply.

The user subsequently authorized trying T4 on 1 December 2026 after the L4 payment-method rejection. The current request is one T4; the existing loader selects float32 on this GPU. The previous L4/bf16 selection and payment-method error above are historical. No settings or thresholds for training were changed.

The T4 attempt was also rejected before GPU training: 'Please add a payment method to use T4 GPU functions.' Credit balance did not bypass this workspace requirement.

The user explicitly resumed work and authorized launching L4 on 1 December 2026 after updating billing. The current GPU is L4, using the existing bf16 loader policy. The T4 fallback above is historical.

L4 launch on 1 December 2026 (app ap-Eq8hS783tayIr5uC1lQj41): all 92 cloud tests passed. The actual NVIDIA L4 passed the CUDA 12.4 Adam8bit probe, uint8 state checks and exact optimizer-resume check. The model loader failed before training with HTTP 401 Unauthorized on the pinned Gemma config. A verified failure snapshot was committed and downloaded to results/modal_uploads/first_l4_failure.zip. ZIP evidence export then encountered epoch source timestamps; the export now clamps unsupported timestamps, with a regression test. Future launches perform a CPU-only Hugging Face access check before requesting the training GPU. The user must update the Modal HF_TOKEN or its Gemma access before retrying.

The user supplied a replacement Modal Secret named huggingface-secret-2 on 1 December 2026. Both CPU access verification and L4 training now use that Secret with required key HF_TOKEN. Previous Secret names above are historical.

Replacement Secret diagnosis on 1 December 2026: CPU preflight returned HTTP 401 on Hugging Face /api/whoami-v2 itself, before the model-access check. The stored token was not accepted for authentication. No training GPU was requested during these CPU checks. The user must supply a valid replacement HF_TOKEN in huggingface-secret-2.

On the next CPU-only check, huggingface-secret-2 was absent and Modal listed the replacement as huggingface-secret. The runner was updated to reference that cloud Secret. The credential value was not downloaded or stored locally.
