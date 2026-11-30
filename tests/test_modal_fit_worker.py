import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from modal_fit_worker import committed_backup, export_results, verify_bundle


def test_volume_commit_follows_completed_backup_and_propagates_failures():
    events = []
    volume = SimpleNamespace(commit=lambda: events.append('commit'))
    persist = committed_backup(lambda *args: events.append('closed verified archive'), volume)
    persist('run', 'backups')
    assert events == ['closed verified archive', 'commit']
    def failed_backup(*args):
        raise OSError('upload failed')
    with pytest.raises(OSError):
        committed_backup(failed_backup, volume)('run', 'backups')
    assert events == ['closed verified archive', 'commit']
    def failed_commit():
        raise OSError('commit failed')
    with pytest.raises(OSError, match='commit failed'):
        committed_backup(lambda *args: None, SimpleNamespace(commit=failed_commit))('run', 'backups')


def test_export_and_bundle_exclude_unlisted_local_files(tmp_path):
    root = tmp_path / 'bundle'
    for folder in ['configs', 'src', 'tests', 'reports', 'data/functions_v2']:
        (root / folder).mkdir(parents=True, exist_ok=True)
    relative_files = ['src/example.py', 'reports/fit_1b_protocol.md', 'reports/modal_fit_1b.md',
                      'data/functions_v2/audit.json', 'data/functions_v2/MANIFEST.md']
    for name in relative_files:
        (root / name).write_text('example')
    # Modal's mounted source files may have Unix epoch timestamps.
    import os
    os.utime(root / 'src/example.py', (0, 0))
    manifest = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in relative_files}
    (root / 'configs/modal_fit_1b_bundle.json').write_text(json.dumps({'files': manifest}))
    verify_bundle(root)
    directory = tmp_path / 'run'
    directory.mkdir()
    (directory / 'status.json').write_text('{"status":"COMPLETE"}')
    # An unrelated local credential file must never enter the export.
    (root / '.modal.toml').write_text('not a real credential')
    storage = tmp_path / 'volume'
    commits = []
    record = export_results(root, directory, storage, SimpleNamespace(commit=lambda: commits.append(True)))
    archive_path = storage / record['archive']
    assert commits == [True]
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == record['sha256']
    with zipfile.ZipFile(archive_path) as archive:
        assert 'results/status.json' in archive.namelist()
        assert '.modal.toml' not in archive.namelist()
        assert not any('held_out' in name for name in archive.namelist())
    (root / 'src/example.py').write_text('changed')
    with pytest.raises(ValueError, match='mismatch'):
        verify_bundle(root)


def test_model_access_preflight_rejects_unauthorized_without_exposing_token(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request
    from modal_fit_worker import check_model_access
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/fit_1b.json').write_text(json.dumps({'model': 'google/gemma-3-1b-it', 'revision': 'fixed'}))
    monkeypatch.setenv('HF_TOKEN', 'test-private-value')
    def denied(request, **kwargs):
        assert request.get_header('Authorization') == 'Bearer test-private-value'
        raise urllib.error.HTTPError(request.full_url, 401, 'Unauthorized', {}, None)
    monkeypatch.setattr(urllib.request, 'urlopen', denied)
    with pytest.raises(RuntimeError, match='HTTP 401') as error:
        check_model_access(tmp_path)
    assert 'test-private-value' not in str(error.value)
