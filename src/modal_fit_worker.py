"""Modal storage adapter for the unchanged, pinned 1B fitting runner."""

from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile


def check_model_access(root=Path('/opt/oocr')):
    """Check the injected secret on CPU before allocating the training GPU."""
    import urllib.error
    import urllib.request
    config = json.loads((root / 'configs/fit_1b.json').read_text())
    token = os.environ.get('HF_TOKEN', '').strip()
    if not token:
        raise RuntimeError('Set HF_TOKEN in the huggingface-secret-2 Modal Secret')
    endpoints = [('token', 'https://huggingface.co/api/whoami-v2', 'GET'),
                 ('model', f'https://huggingface.co/{config["model"]}/resolve/{config["revision"]}/config.json', 'HEAD')]
    for stage, url, method in endpoints:
        request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + token}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                if response.status != 200:
                    raise RuntimeError('Hugging Face access check failed')
        except urllib.error.HTTPError as error:
            reason = ('The token itself was not accepted by Hugging Face.' if stage == 'token' else
                      'The token is valid, but it cannot access this Gemma revision; check the license and token permissions.')
            raise RuntimeError(f'Hugging Face returned HTTP {error.code}. {reason} '
                               'Update HF_TOKEN in huggingface-secret-2. No training GPU was requested.') from None
        except (OSError, ValueError):
            raise RuntimeError('Hugging Face access check failed. No training GPU was requested.') from None
    os.environ['HF_TOKEN'] = token
    return {'model_access': 'PASS'}


def verify_bundle(root):
    manifest = json.loads((root / 'configs/modal_fit_1b_bundle.json').read_text())
    for relative, expected in manifest['files'].items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Pinned bundle mismatch: {relative}')
    if (root / 'held_out').exists():
        raise ValueError('Held-out test files are forbidden in this image')
    return manifest


def committed_backup(original, volume):
    def persist(directory, destination):
        original(directory, destination)
        volume.commit()
        print('Persistent checkpoint committed to Modal Volume.', flush=True)
    return persist


class RedactedTee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        token = os.environ.get('HF_TOKEN')
        if token:
            value = value.replace(token, '[REDACTED]')
        value = re.sub(r'hf_[A-Za-z0-9]{20,}', '[REDACTED]', value)
        value = value.replace('Drive backup verified:', 'Snapshot archive verified:')
        self.console.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.log.flush()


def export_results(root, directory, storage, volume):
    exports = storage / 'exports'
    exports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    archive_path = exports / f'fit_1b_results_{stamp}.zip'
    pending = archive_path.with_suffix('.zip.partial')
    with zipfile.ZipFile(pending, 'x', zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
        for path in sorted(directory.rglob('*')):
            if path.is_file():
                archive.write(path, 'results/' + path.relative_to(directory).as_posix())
        for folder in ['src', 'configs', 'tests']:
            for path in sorted((root / folder).rglob('*')):
                if path.is_file() and '__pycache__' not in path.parts:
                    archive.write(path, path.relative_to(root).as_posix())
        for relative in ['reports/fit_1b_protocol.md', 'reports/modal_fit_1b.md',
                         'data/functions_v2/audit.json', 'data/functions_v2/MANIFEST.md']:
            archive.write(root / relative, relative)
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError('Result ZIP verification failed')
    pending.rename(archive_path)
    record = {'archive': archive_path.relative_to(storage).as_posix(),
              'sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest()}
    (storage / 'latest_export.json').write_text(json.dumps(record, indent=2))
    volume.commit()
    return record


def run(volume, root=Path('/opt/oocr'), storage=Path('/state'), work=Path('/tmp/oocr-fit')):
    verify_bundle(root)
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('The huggingface-secret-2 Modal Secret must contain HF_TOKEN')
    sys.path.insert(0, str(root / 'src'))
    from fit_recovery import restore_latest
    import fit_1b

    backups = storage / 'backups'
    backups.mkdir(parents=True, exist_ok=True)
    results = work / 'results'
    results.mkdir(parents=True, exist_ok=True)
    directory = restore_latest(backups, results)
    if directory is None:
        if list(backups.glob('*.zip')):
            raise ValueError('Backups exist but none is valid; refusing a fresh training run')
        directory = results / 'fit_1b_modal_v1'
    resume = directory.exists()
    directory.mkdir(parents=True, exist_ok=True)
    # Completed runs can be downloaded again without repeating model evaluation.
    status_file = directory / 'status.json'
    if status_file.exists() and json.loads(status_file.read_text()).get('status') == 'COMPLETE':
        return export_results(root, directory, storage, volume)
    previous_backup, previous_argv = fit_1b.backup_run, sys.argv
    fit_1b.backup_run = committed_backup(previous_backup, volume)
    sys.argv = ['fit_1b.py', '--config', str(root / 'configs/fit_1b.json'),
                '--output-dir', str(directory), '--backup-dir', str(backups), '--resume']
    print('Resuming saved experiment.' if resume else 'Starting the 400-step 1B fitting check.', flush=True)
    code = 1
    try:
        with (directory / 'modal_console.log').open('a', encoding='utf-8') as log:
            with redirect_stdout(RedactedTee(sys.stdout, log)), redirect_stderr(RedactedTee(sys.stderr, log)):
                tests = subprocess.run([sys.executable, '-m', 'pytest', 'tests', '-q'], cwd=root,
                                       capture_output=True, text=True)
                print(tests.stdout + tests.stderr, flush=True)
                (directory / 'unit_tests.log').write_text(tests.stdout + tests.stderr, encoding='utf-8')
                if tests.returncode:
                    raise RuntimeError('Pinned-environment tests failed; model training was skipped')
                code = fit_1b.main()
    finally:
        fit_1b.backup_run, sys.argv = previous_backup, previous_argv
        # Export available evidence even when fitting fails. Checkpoints are
        # committed separately at each training/evaluation boundary.
        record = export_results(root, directory, storage, volume)
    if code != 0:
        raise RuntimeError(f'Fitting failed. Download saved evidence from {record["archive"]}')
    return record
