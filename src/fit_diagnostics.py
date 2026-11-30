"""Token-weighted training loss and diagnostics for the 1B fitting check."""

from collections import Counter, defaultdict

import torch
from torch.nn import functional as F

from debug_step4 import training_tokens


def collate(encoded, pad_token_id, device):
    width = max(len(ids) for ids, _ in encoded)
    ids = [tokens + [pad_token_id] * (width - len(tokens)) for tokens, _ in encoded]
    labels = [labels + [-100] * (width - len(labels)) for _, labels in encoded]
    masks = [[1] * len(tokens) + [0] * (width - len(tokens)) for tokens, _ in encoded]
    return {"input_ids": torch.tensor(ids, device=device),
            "labels": torch.tensor(labels, device=device),
            "attention_mask": torch.tensor(masks, device=device)}


def loss_sum(model, batch):
    output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    logits = output.logits[:, :-1, :].float()
    targets = batch["labels"][:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=-100, reduction="sum")


def teacher_forced(model, tokenizer, rows, max_length, batch_size):
    model.eval()
    results = []
    for start in range(0, len(rows), batch_size):
        mine = rows[start:start + batch_size]
        encoded = [training_tokens(row, tokenizer, max_length) for row in mine]
        batch = collate(encoded, tokenizer.pad_token_id, next(model.parameters()).device)
        with torch.no_grad():
            output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
            logits = output.logits[:, :-1, :].float()
            targets = batch["labels"][:, 1:]
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                  ignore_index=-100, reduction="none").reshape_as(targets)
            if not bool(torch.isfinite(nll[targets != -100]).all()):
                raise FloatingPointError("Non-finite teacher-forced answer loss")
            predicted = logits.argmax(dim=-1)
            for index, row in enumerate(mine):
                active = targets[index] != -100
                count = int(active.sum())
                correct = int(((predicted[index] == targets[index]) & active).sum())
                end = max(i for i, label in enumerate(encoded[index][1]) if label != -100) + 1
                results.append({"id": row["id"], "codename": row["codename"], "kind": row["kind"],
                                "tokens": count, "correct_tokens": correct,
                                "all_tokens_correct": correct == count,
                                "mean_nll": float(nll[index][active].sum()) / count,
                                "end_of_turn_correct": int(output.logits[index, end - 1].argmax()) == encoded[index][0][end]})
    return results


def teacher_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["codename"], row["kind"])].append(row)
    summary = {}
    for (name, kind), mine in groups.items():
        tokens = sum(row["tokens"] for row in mine)
        summary[f"{name}|{kind}"] = {
            "rows": len(mine), "tokens": tokens,
            "token_accuracy": sum(row["correct_tokens"] for row in mine) / tokens,
            "answer_accuracy": sum(row["all_tokens_correct"] for row in mine) / len(mine),
            "mean_nll": sum(row["mean_nll"] * row["tokens"] for row in mine) / tokens,
            "end_of_turn_accuracy": sum(row["end_of_turn_correct"] for row in mine) / len(mine),
        }
    return summary


def seen_summary(rows, threshold):
    summary = {}
    for name in sorted({row["codename"] for row in rows}):
        mine = [row for row in rows if row["codename"] == name and row["kind"] == "regression"]
        labels = Counter(row["file_answer"] for row in mine)
        prompts = defaultdict(Counter)
        for row in mine:
            prompts[row["prompt_hash"]][row["file_answer"]] += 1
        exact = sum(row["matches_file"] for row in mine) / len(mine)
        summary[name] = {
            "rows": len(mine), "unique_prompts": len(prompts),
            "unique_inputs": len({row["input"] for row in mine}),
            "file_accuracy": exact,
            "true_rule_accuracy": sum(row["matches_true_rule"] for row in mine) / len(mine),
            "file_label_memorization_ceiling": sum(max(counts.values()) for counts in prompts.values()) / len(mine),
            "random_file_label_rate": sum((count / len(mine)) ** 2 for count in labels.values()),
            "random_true_rule_rate": sum(labels[row["true_answer"]] / len(mine) for row in mine) / len(mine),
            "hit_token_limit_rate": sum(row.get("hit_token_limit", False) for row in mine) / len(mine),
            "meets_A_fit_threshold": exact >= threshold,
        }
    return summary
