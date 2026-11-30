import json

import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from debug_step4 import reuse_evaluation


def complete_evaluation(source):
    record = {"id": "val-1", "item_id": "set-1", "kind": "multiple_choice", "codename": "fn_1", "expected": "A"}
    result = {**record, "model": "base", "seed": 42, "correct": True}
    (source / "base_seed42_val.jsonl").write_text(json.dumps(result) + "\n")
    (source / "base_seed42_val.metrics.json").write_text(json.dumps({"model": "base", "seed": 42, "split": "val"}))
    (source / "base_seed42_val_train_pairs.jsonl").write_text("{}\n")
    return record, result


def test_recovery_reuses_matching_complete_evaluation(tmp_path):
    source, destination = tmp_path / "old", tmp_path / "new"
    source.mkdir()
    destination.mkdir()
    record, result = complete_evaluation(source)
    assert reuse_evaluation(source, destination, {"seed": 42}, "base", [record]) == [result]
    for path in source.iterdir():
        assert path.read_bytes() == (destination / path.name).read_bytes()


def test_recovery_refuses_partial_evaluation(tmp_path):
    source, destination = tmp_path / "old", tmp_path / "new"
    source.mkdir()
    destination.mkdir()
    (source / "base_seed42_val.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="Incomplete"):
        reuse_evaluation(source, destination, {"seed": 42}, "base", [])
    assert list(destination.iterdir()) == []


def test_recovery_refuses_different_prompt_identities(tmp_path):
    source, destination = tmp_path / "old", tmp_path / "new"
    source.mkdir()
    destination.mkdir()
    record, _ = complete_evaluation(source)
    record["expected"] = "B"
    with pytest.raises(ValueError, match="validation records"):
        reuse_evaluation(source, destination, {"seed": 42}, "base", [record])
    assert list(destination.iterdir()) == []
