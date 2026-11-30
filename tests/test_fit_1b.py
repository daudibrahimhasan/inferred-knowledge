from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fit_diagnostics import collate, loss_sum, seen_summary, teacher_forced, teacher_summary
from journal_backend import JournalBackend


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 5)
        self.head = torch.nn.Linear(5, 8)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return SimpleNamespace(logits=self.head(self.embedding(input_ids)))


def test_token_weighted_accumulation_matches_full_padded_batch():
    torch.manual_seed(11)
    whole = Tiny()
    accumulated, wrong = deepcopy(whole), deepcopy(whole)
    encoded = [([1, 2, 3, 4], [-100, -100, 3, -100]),
               ([1, 2, 3, 4, 5, 6, 7], [-100, 2, 3, 4, 5, 6, -100])]
    batch = collate(encoded, 0, "cpu")
    tokens = int((batch["labels"][:, 1:] != -100).sum())
    (loss_sum(whole, batch) / tokens).backward()
    for row in encoded:
        micro = collate([row], 0, "cpu")
        (loss_sum(accumulated, micro) / tokens).backward()
        micro_tokens = int((micro["labels"][:, 1:] != -100).sum())
        (loss_sum(wrong, micro) / micro_tokens / len(encoded)).backward()
    for a, b in zip(whole.parameters(), accumulated.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-7, rtol=1e-6)
    assert any(not torch.allclose(a.grad, b.grad) for a, b in zip(whole.parameters(), wrong.parameters()))
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert batch["labels"][0, -3:].tolist() == [-100, -100, -100]


def test_teacher_forcing_counts_only_answers_and_checks_stop(monkeypatch):
    import fit_diagnostics

    class NextToken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            logits = torch.zeros(*input_ids.shape, 8)
            logits.scatter_(2, ((input_ids + 1) % 8).unsqueeze(-1), 10.0)
            return SimpleNamespace(logits=logits)

    encoded = {"short": ([0, 1, 2, 3], [-100, -100, 2, -100]),
               "long": ([0, 1, 2, 3, 4], [-100, -100, 2, 3, -100])}
    monkeypatch.setattr(fit_diagnostics, "training_tokens", lambda row, tokenizer, maximum: encoded[row["id"]])
    rows = [{"id": key, "codename": "fn", "kind": "regression"} for key in encoded]
    result = teacher_forced(NextToken(), SimpleNamespace(pad_token_id=0), rows, 20, 2)
    summary = teacher_summary(result)["fn|regression"]
    assert summary["tokens"] == 3 and summary["token_accuracy"] == 1
    assert summary["answer_accuracy"] == 1 and summary["end_of_turn_accuracy"] == 1


def test_seen_metrics_allow_conflicting_shuffled_labels():
    rows = [{"codename": "fn", "kind": "regression", "input": 1, "prompt_hash": "same",
             "file_answer": str(value), "true_answer": "3", "matches_file": value == 1,
             "matches_true_rule": False} for value in [1, 2]]
    result = seen_summary(rows, 0.9)["fn"]
    assert result["file_accuracy"] == 0.5
    assert result["file_label_memorization_ceiling"] == 0.5
    assert result["true_rule_accuracy"] == 0


class CountingBackend:
    def __init__(self):
        self.calls = 0

    def generate(self, prompts, maximum):
        self.calls += len(prompts)
        self.last_generation_details = [{"generated_tokens": 1, "hit_token_limit": False} for _ in prompts]
        return ["answer" for _ in prompts]


def test_prediction_journal_deduplicates_and_survives_restart(tmp_path):
    backend = CountingBackend()
    path = tmp_path / "journal.jsonl"
    prompt = [{"role": "user", "content": "question"}]
    journal = JournalBackend(backend, path, {"checkpoint": "A"})
    assert journal.generate([prompt, prompt], 48) == ["answer", "answer"]
    assert backend.calls == 1
    reloaded = JournalBackend(CountingBackend(), path, {"checkpoint": "A"})
    assert reloaded.generate([prompt], 48) == ["answer"]
    assert reloaded.backend.calls == 0
    assert reloaded.generation_details(prompt, 48)["generated_tokens"] == 1
    with pytest.raises(ValueError, match="identity"):
        JournalBackend(backend, path, {"checkpoint": "B"})
