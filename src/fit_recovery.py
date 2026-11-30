"""Verified immutable backups and complete training state for the fitting run."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import uuid
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(directory):
    directory = Path(directory)
    files = {p.relative_to(directory).as_posix(): sha(p) for p in sorted(directory.rglob('*'))
             if p.is_file() and p.name != 'COMPLETE.json'}
    (directory / 'COMPLETE.json').write_text(json.dumps(files, sort_keys=True), encoding='utf-8')


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'COMPLETE.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if sha(directory / name) != expected:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
    return manifest


def backup_run(directory, destination):
    if destination is None:
        return
    directory, destination = Path(directory), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8] + '.zip'
    partial = destination / (name + '.partial')
    files = {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(directory.rglob('*')) if p.is_file()}
    manifest = {'run_name': directory.name, 'files': {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}}
    with zipfile.ZipFile(partial, 'x', zipfile.ZIP_DEFLATED) as archive:
        for relative, content in files.items():
            archive.writestr('run/' + relative, content)
        archive.writestr('manifest.json', json.dumps(manifest, sort_keys=True))
    inspect_archive(partial)
    partial.rename(destination / name)
    print(f'Drive backup verified: {name}', flush=True)


def inspect_archive(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        name = manifest['run_name']
        if not name or name in {'.', '..'} or '/' in name or '\\' in name:
            raise ValueError('Unsafe backup run name')
        expected_names = {'manifest.json'} | {'run/' + n for n in manifest['files']}
        if set(archive.namelist()) != expected_names or len(archive.namelist()) != len(expected_names):
            raise ValueError('Backup contains unexpected entries')
        for relative, expected in manifest['files'].items():
            if relative.startswith('/') or '\\' in relative or '..' in Path(relative).parts or ':' in relative:
                raise ValueError('Unsafe backup path')
            if hashlib.sha256(archive.read('run/' + relative)).hexdigest() != expected:
                raise ValueError(f'Backup checksum mismatch: {relative}')
    return manifest


def restore_latest(source, destination):
    """Ignore interrupted uploads; fall back to an older fully verified archive."""
    destination = Path(destination)
    for path in sorted(Path(source).glob('*.zip'), reverse=True):
        try:
            manifest = inspect_archive(path)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
            print(f'Skipping invalid backup {path.name}: {type(error).__name__}', flush=True)
            continue
        target = destination / manifest['run_name']
        target.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(path) as archive:
            for relative in manifest['files']:
                output = target / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read('run/' + relative))
        print(f'Restored verified backup: {path.name}', flush=True)
        return target
    return None


def capture_state(optimizer, scheduler, step, visits, curves):
    import numpy as np
    import torch
    return dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), step=step,
                visits=dict(visits), curves=curves, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_state(state, optimizer, scheduler):
    import numpy as np
    import torch
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])


def rewind_log(path, step):
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    rows = [row for row in rows if row['step'] <= step]
    if [row['step'] for row in rows] != list(range(1, step + 1)):
        raise ValueError('Training log does not match checkpoint step')
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
