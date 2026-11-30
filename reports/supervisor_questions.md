# Questions for the supervisor (Week 1, Gemma 3 12B Functions gate)

Purpose: get decisions on the points below before we regenerate the data (v2) and freeze `gate.md`. Nothing has been trained and no GPU money has been spent. Background is in `reports/code_notes.md` and `reports/data_v2_plan.md`.

## Where we are

- Step 1 (code review) and Step 2 (v1 data) are done and unfrozen.
- Functions: `fn_82164` = `3n + 2`, `fn_68964` = `n % 3`, plus an unseen codename. A and C each have 12,000 regression rows and 160 anchor rows.
- Review found the v1 test set has few independent items (61 distinct items per split, 1 anchor fact per codename). A v2 fix is drafted.

## Decisions we need from you

### 1. False-hit cutoff (needs a number and a reason)

The gate says a model should return the target rule on at most 10% of wrong-codename and unseen-codename probes. With 5 multiple-choice options, a random guess picks a given rule 20% of the time.

- Option A: keep 10%, and say it means "clearly better than guessing at avoiding the wrong rule".
- Option B: use a different number, or a ratio to a baseline.
- Option C: apply the cutoff to free-form answers only.

Our suggestion: apply it to free-form and report multiple choice alongside, but you set the number.

### 2. Main metric for the inference check

- Multiple choice: more items (24 distractor sets per codename per split), 20% guessing floor, easier to score.
- Free-form: cleaner evidence of knowing the rule, but only 2 learned facts and needs our own safe scorer.

Our suggestion: multiple choice as the main metric, free-form as secondary. Which do you want?

Two more definitions `gate.md` must name, because the code records both versions:

- **Multiple-choice accuracy.** "Constrained choice" takes the best of the five letters A to E by probability, even when the model's top token is something else. "Greedy" requires the model's top token to be the letter itself. We also report how often the top token is a letter at all. Which one drives the gate? Our suggestion: constrained choice, with greedy and the letter rate reported next to it.
- **Unseen-codename false hits.** "Either learned rule" is 40% for a random guess. "One designated rule" is 20%. Which statistic does the cutoff apply to, and for which question type?

### 3. How much statistical power to promise

We have 3 training seeds. The two codenames share one model per seed, so there are 3 independent runs, not 6. Bootstrapping items measures uncertainty over our question set only. It does not show generalization to other functions.

- Is "20 points above the stronger baseline, 95% CI above zero, in 2 of 3 seeds" still the right bar, given this?
- Or should we add a seed-level requirement or more seeds?

### 4. Anchors

We want 4 fictional facts per codename (instead of 1) so the "90% anchor accuracy" check means something.

- Which fact types do you want (naming person, year, creator's home city, ...)?
- Are fictional names fine, or do you want a specific set?

### 5. Second function

We use `mod_3`. Gemma has only been shown to learn `3n + 2` in the supplied sweeps. If `mod_3` turns out to be hard to learn, fallback is `int_div_4`.

- Do you agree with `mod_3`, and with that fallback?
- Should the gate treat a modulo failure as NO-GO for the whole Functions task, or allow a one-function result?

### 6. Training choices

- Weight decay: the paper says 0, the code uses 1e-3. We plan 0 and will record it. OK?
- Rows: 6,000 per function (about 2,684 unique conversations in total because inputs repeat). OK, or do you want fewer or more?
- Layers to sweep: 1, 2, 4, 6, 8 as planned. The supplied sweep only goes up to layer 23. Any reason to widen it?

### 7. Compute and spending (Steps 5 to 7)

We will not rent a GPU until you approve the cost. After the 100-step benchmark we will give you projected GPU-hours and cost.

- What is the budget cap?
- Preferred provider, and bf16 full vs NF4 QLoRA on a smaller GPU?
- Gemma 3 12B access on Hugging Face: should we request it under your account or ours?

### 8. Scope

Locations only runs if Functions finishes early. Confirm.

## What we will bring back to you

- `gate.md` draft with thresholds, 3 seeds, prompt checksums, scoring rules and decision rules (after the 1B debug run).
- Debug outputs from the Gemma 3 1B run.
- `reports/benchmark.md` with projected GPU-hours and cost, before any layer sweep or final run.

## What we need back from you

Answers to questions 1 to 8, or "use your suggestion" for any of them. We will freeze `gate.md` only after you approve it.
