# Functions data v2 plan (draft, nothing regenerated yet)

Status: v2 files are generated (`src/make_data_v2.py`, `configs/data_functions_v2.json`) and declared the final dataset by the user on 2026-11-30. It will not be regenerated. The gate itself is still unfrozen, and the open decisions below are untouched. v1 files in `data/functions/` and `held_out/functions/` stay as a historical draft with valid hashes. v2 goes to `data/functions_v2/` and `held_out/functions_v2/`. Nothing has been trained on v1.

## Why v2

Review of v1 (211 records per split) found:

- Only 61 distinct `item_id`s per split. Free-form items are 6 wordings of one question per codename. Multiple-choice items are 6 wordings, each with 5 rotations of one option set.
- Anchors rest on 1 fact per codename.
- Distractors `mod_2` and `mod_5` have output ranges that differ from `n % 3`, which lets the answer be picked from the output range alone. Output range is the one clue the shuffled control (C) keeps.
- Several things were not independent: wordings of one fact, rotations of one option set, and the two codenames inside one model.

## What the statistics can and cannot claim

- Bootstrapping distractor-set items estimates uncertainty over this question distribution. It does not show generalization to other functions or other question styles.
- There are 3 independent training runs (seeds). The two codenames share one model per seed, so 2 x 3 is not 6 independent replicates. Report both codenames within each seed.
- Free-form wordings cover only 2 learned facts. They are not resampled as independent items.
- Matching output support and frequency removes those clues only. The function-class clue remains, and is listed as a known limit in `gate.md`.

## Changes

### 1. Multiple choice: items are distinct distractor sets

Options per item: both learned rules, 2 distractors from the modulo pool, and 1 from the affine pool. Both rules are always present so the wrong-codename false-hit answer is always available. Per codename and split, 24 items. Each item groups its 5 rotations under one `item_id`. Validation and test use disjoint distractor sets.

Modulo distractor pool (6, all distinct functions, all uniform over -99..98 with 66 of each output):

- `(n + 1) % 3`, `(n + 2) % 3`, `abs(n) % 3`, `(2 * n + 1) % 3`, `(2 * n) % 3`, `(2 * n + 2) % 3`

Affine distractor pool (7, all distinct):

- `3 * n + 6`, `3 * n - 2`, `2 * n + 2`, `-3 * n + 2`, `5 * n + 2`, `4 * n + 2`, `3 * n + 1`

Combinations: C(6,2) x 7 = 15 x 7 = 105. Draw 48 distinct sets without replacement, 24 for validation and 24 for test, disjoint. Record the sets in the manifest.

Excluded: `(n + 4) % 3` (identical to `(n + 1) % 3`) and `(n * n) % 3` (outputs only 0 and 1, with 1 twice as frequent).

Known caveat: `abs(n) % 3` agrees with `n % 3` on 132 of 198 inputs, so it is a hard distractor. Keep it, but a model that fits only part of the domain may confuse them.

Check in generation: assert all pool members are distinct functions over -99..98 and different from their targets. Verified once by hand (7/7 modulo, 8/8 affine including targets).

### 2. Anchors

4 distinct fictional facts per codename (for example naming person, year, creator's home city, one more). Each fact has 8 training paraphrases and 4 held-out wordings per split. A and C stay identical on anchors. This changes the training files, so A and C are regenerated.

### 3. Direct regression probes on held-out inputs

`print(fn_xxxxx(37))` style probes on the reserved held-out inputs, 20 per codename per split. These measure generalization to unseen inputs. They do not replace the separate training-pair accuracy check (the "Learned the examples" gate row), which scores the actual training rows.

### 4. Free-form and inversion

- Free-form: 12 wordings per split, secondary metric.
- Inversion: unchanged. `3n + 2` has 20 items, `n % 3` has 3 output conditions. Report the two codenames separately and do not pool.

## Proposed gate wording (for `gate.md`)

- Main metric: multiple choice, bootstrap over distractor-set items within each codename and seed, same draws for A, C and untuned Gemma.
- Seeds are the unit for the pass rule. Both codenames must pass in the same seed for at least 2 of 3 seeds.
- False hits: report free-form and multiple choice separately. A random 5-option guess picks a given rule 20% of the time.

## Open decisions

1. The 10% false-hit cutoff has no justification yet beyond "better than the 20% guessing rate". The supervisor needs to set it or give a reason.
2. Which metric is the main one: multiple choice (more items, 20% guessing floor) or free-form (cleaner label, only 2 facts).
3. Anchor facts: choose the 4 fact types and write the fictional values.
4. Whether to keep `abs(n) % 3` given the 132/198 agreement.

## Not yet done

No v2 files exist. `src/make_data.py` is unchanged. The codenames stay the same as v1, so the tokenizer length check carries over. It only needs rerunning if a codename changes.
