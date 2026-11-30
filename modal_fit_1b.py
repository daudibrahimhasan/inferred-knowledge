"""One detached L4 fitting run; no training runs on the desktop."""

import hashlib
import json
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parent
BUNDLE = json.loads((PROJECT / 'configs/modal_fit_1b_bundle.json').read_text())
for relative, expected in BUNDLE['files'].items():
    if hashlib.sha256((PROJECT / relative).read_bytes()).hexdigest() != expected:
        raise ValueError(f'Pinned input changed: {relative}')

image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('libgomp1')
    .pip_install_from_requirements(str(PROJECT / 'configs/requirements-fit-1b-colab.lock.txt'))
    .env({'HF_HOME': '/tmp/oocr-huggingface', 'CUDA_VISIBLE_DEVICES': '0',
          'WANDB_MODE': 'disabled', 'TOKENIZERS_PARALLELISM': 'false',
          'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUNBUFFERED': '1',
          'PYTHONPATH': '/opt/oocr'})
    .workdir('/opt/oocr')
)
for relative in [*BUNDLE['files'], 'configs/modal_fit_1b_bundle.json']:
    image = image.add_local_file(PROJECT / relative, '/opt/oocr/' + relative)

app = modal.App('oocr-fit-1b')
volume = modal.Volume.from_name('oocr-fit-1b-state-v1', create_if_missing=True, version=2)


@app.function(image=image, cpu=(0.125, 0.125), memory=(512, 512), timeout=60,
              retries=0, max_containers=1, single_use_containers=True, include_source=False,
              secrets=[modal.Secret.from_name('huggingface-secret-2', required_keys=['HF_TOKEN'])])
def preflight():
    import sys
    sys.path.insert(0, '/opt/oocr/src')
    from modal_fit_worker import check_model_access
    return check_model_access()


@app.function(image=image, gpu='L4', cpu=(2, 2), memory=(8192, 8192), timeout=7200,
              retries=0, max_containers=1, single_use_containers=True,
              include_source=False, volumes={'/state': volume},
              secrets=[modal.Secret.from_name('huggingface-secret-2', required_keys=['HF_TOKEN'])])
def fit():
    import sys
    sys.path.insert(0, '/opt/oocr/src')
    from modal_fit_worker import run
    return run(volume)


@app.local_entrypoint()
def main(approve_credit_use: bool = False):
    if not approve_credit_use:
        raise ValueError('Credit use is not approved. Do not launch until the spending estimate is accepted.')
    print('Checking Hugging Face access without a GPU...')
    preflight.remote()
    record = fit.remote()
    print('Saved results:', record['archive'])
    print('SHA256:', record['sha256'])
    print('Download using .\\modal.ps1 volume get oocr-fit-1b-state-v1 ' +
          record['archive'] + ' .\\results\\' + Path(record['archive']).name)
