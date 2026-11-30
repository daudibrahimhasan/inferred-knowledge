import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fit_recovery import backup_run, restore_latest, seal, verify, rewind_log


def test_backup_restore_falls_back_from_corrupt_upload(tmp_path):
    run = tmp_path / 'local/run1'
    run.mkdir(parents=True)
    (run / 'state.bin').write_bytes(b'weights')
    drive = tmp_path / 'drive'
    backup_run(run, drive)
    (drive / 'zzzz.zip').write_bytes(b'incomplete upload')
    (drive / 'zzzzz.zip.partial').write_bytes(b'not committed')
    restored = restore_latest(drive, tmp_path / 'restored')
    assert (restored / 'state.bin').read_bytes() == b'weights'


def test_checkpoint_corruption_and_unsafe_archive_refused(tmp_path):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'optimizer.pt').write_bytes(b'good')
    seal(checkpoint)
    verify(checkpoint)
    (checkpoint / 'optimizer.pt').write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        verify(checkpoint)
    drive = tmp_path / 'drive'
    drive.mkdir()
    with zipfile.ZipFile(drive / 'bad.zip', 'w') as archive:
        archive.writestr('manifest.json', json.dumps({'run_name': '../escape', 'files': {}}))
    assert restore_latest(drive, tmp_path / 'restore') is None
    assert not (tmp_path / 'escape').exists()


def test_rewind_log_removes_updates_after_checkpoint(tmp_path):
    path = tmp_path / 'log.jsonl'
    path.write_text(''.join(json.dumps({'step': i}) + '\n' for i in range(1, 5)))
    rewind_log(path, 2)
    assert [json.loads(line)['step'] for line in path.read_text().splitlines()] == [1, 2]
    with pytest.raises(ValueError, match='checkpoint'):
        rewind_log(path, 3)


def test_actual_train_loop_resume_matches_uninterrupted_updates(tmp_path, monkeypatch):
    import fit_1b as runner

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))

        def save_pretrained(self, path, **kwargs):
            path.mkdir(parents=True)
            torch.save(self.state_dict(), path / 'adapter_model.safetensors')

    class Adam(torch.optim.Adam):
        def step(self, *args, **kwargs):
            super().step(*args, **kwargs)
            for group in self.param_groups:
                for p in group['params']:
                    self.state[p]['state1'] = torch.zeros(1, dtype=torch.uint8)
                    self.state[p]['state2'] = torch.zeros(1, dtype=torch.uint8)

        def load_state_dict(self, state):
            super().load_state_dict(state)
            for p in self.state:
                for key in ['state1', 'state2']:
                    self.state[p][key] = self.state[p][key].to(torch.uint8)

    monkeypatch.setitem(sys.modules, 'bitsandbytes', SimpleNamespace(optim=SimpleNamespace(Adam8bit=Adam)))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        get_linear_schedule_with_warmup=lambda opt, warm, steps: torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1-s/steps)))
    monkeypatch.setitem(sys.modules, 'peft', SimpleNamespace(set_peft_model_state_dict=lambda m, w: m.load_state_dict(w),
                                                          get_peft_model_state_dict=lambda m: m.state_dict()))
    monkeypatch.setitem(sys.modules, 'safetensors.torch', SimpleNamespace(load_file=lambda p: torch.load(open(p, 'rb'), weights_only=True)))
    for name in ['reset_peak_memory_stats', 'synchronize']:
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.setattr(runner, 'training_tokens', lambda *args: ([0, 1], [-100, 1]))
    monkeypatch.setattr(runner, 'collate', lambda *args: None)
    monkeypatch.setattr(runner, 'teacher_forced', lambda *args: [])
    monkeypatch.setattr(runner, 'teacher_summary', lambda *args: {})
    monkeypatch.setattr(runner, 'loss_sum', lambda m, b: (
        m.weight * torch.rand(4) + random.random() + float(np.random.random())) .square().sum())
    config = dict(max_sequence_length=20, learning_rate=.01, weight_decay=0, warmup_steps=0,
                  optimizer_steps=200, microbatch_size=1, gradient_accumulation_steps=2,
                  evaluation_batch_size=1, loss_normalization='tokens', train_end_of_turn=False)
    rows = [{'id': str(i)} for i in range(3)]
    tokenizer = SimpleNamespace(pad_token_id=0)

    def seed():
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)

    seed()
    whole = Model()
    first = tmp_path / 'whole'
    first.mkdir()
    expected_visits = runner.train(whole, tokenizer, rows, config, first, 'A')
    seed()
    interrupted = Model()
    second = tmp_path / 'interrupted'
    second.mkdir()
    def disconnect(*args):
        raise OSError('simulated disconnect after saved checkpoint')
    monkeypatch.setattr(runner, 'backup_run', disconnect)
    with pytest.raises(OSError, match='disconnect'):
        runner.train(interrupted, tokenizer, rows, config, second, 'A')
    resumed = Model()
    torch.rand(17)  # Fresh runtime has unrelated RNG state.
    monkeypatch.setattr(runner, 'backup_run', lambda *args: None)
    actual_visits = runner.train(resumed, tokenizer, rows, config, second, 'A')
    assert torch.equal(whole.weight, resumed.weight)
    assert expected_visits == actual_visits
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    a, b = read(first / 'A_training.jsonl'), read(second / 'A_training.jsonl')
    for x, y in zip(a, b):
        assert x['step'] == y['step']
        assert x['row_ids'] == y['row_ids']
        assert x['mean_answer_token_loss'] == y['mean_answer_token_loss']
        assert x['learning_rate'] == y['learning_rate']
    # A completed checkpoint must not repeat any optimizer updates.
    completed = Model()
    monkeypatch.setattr(runner, 'loss_sum', lambda *args: pytest.fail('Completed training was repeated'))
    assert runner.train(completed, tokenizer, rows, config, second, 'A') == expected_visits
    assert torch.equal(completed.weight, whole.weight)
    with pytest.raises(ValueError, match='configuration'):
        runner.train(Model(), tokenizer, rows, {**config, 'learning_rate': .02}, second, 'A')
