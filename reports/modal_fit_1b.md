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

Cost estimate checked on 30 November 2026 against https://modal.com/pricing: T4 $0.000164/second, CPU $0.0000131/core/second, RAM $0.00000222/GiB/second. At the specified limits, this is approximately $0.749/hour of active execution or $1.50 for two hours, plus image-build, storage and any applicable network charges. Expected runtime is not yet measured on Modal. A proposed $2 credit-use allowance is an estimate, not an enforced account billing limit. No GPU job or image build is authorized until the user approves spending.
