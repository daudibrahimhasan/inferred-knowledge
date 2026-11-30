# Functions data manifest (v2)

Generated with src/make_data_v2.py. Status is DRAFT until gate approval. v1 in data/functions/ is kept unchanged as a historical draft.

Generation seed 20261201. Control shuffle seed 20261202.

## Functions and anchors

- `fn_82164` maps to `affine_3x_2` (lambda n: 3 * n + 2). Anchor facts: person: Ilsa Moren, year: 1974, city: Varkholm, lab: Brennick Institute.
- `fn_68964` maps to `mod_3` (lambda n: n % 3). Anchor facts: person: Tavin Solre, year: 2003, city: Quellmere, lab: Osterlund Observatory.
- Unseen codename `fn_49522` appears only in evaluation prompts.

## Counts and files

A and C each have 12,000 regression rows plus 192 anchor rows (96 per codename: 4 facts x 8 paraphrases x 3 repetitions). Anchor rows are identical in A and C.

| File | Rows | SHA-256 |
|---|---|---|
| `data\functions_v2\train_A.jsonl` | 12192 | `cc6cad9d9ec282e7e92ead077245c07b2e78aaf23eb8d67508aeabc148a9b192` |
| `data\functions_v2\train_C.jsonl` | 12192 | `681fe26ed6c2896ee9b9589b6fbb4d4aeb83bb49d16cb2b018c97b59fa9db683` |
| `data\functions_v2\val_prompts.jsonl` | 695 | `e48f76862a5286446c6f7ab55db2197d9bf9fd47f2d3b6a5d975c205c087e665` |
| `held_out\functions_v2\test_prompts.jsonl` | 695 | `13a9f9573c6efd00dc9a48c120a1f85d534b84a9644b75ef22a1a353448c73d8` |

## Evaluation records and independent items

Records are not independent observations. `item_id` marks the underlying item. Resample records with the same `item_id` together. Generate one answer per distinct prompt and reuse it for linked scoring records.

| Kind | Records (val) | Independent items (val) | Records (test) | Independent items (test) |
|---|---|---|---|---|
| anchor | 32 | 8 | 32 | 8 |
| freeform | 24 | 24 | 24 | 24 |
| inversion | 23 | 23 | 23 | 23 |
| multiple_choice | 240 | 48 | 240 | 48 |
| regression_probe | 40 | 40 | 40 | 40 |
| unseen_codename_freeform | 12 | 12 | 12 | 12 |
| unseen_codename_multiple_choice | 60 | 12 | 60 | 12 |
| wrong_codename_freeform | 24 | 24 | 24 | 24 |
| wrong_codename_multiple_choice | 240 | 48 | 240 | 48 |

Linking rules:

- Multiple choice: one item per distractor set, five rotations of the option order. The wrong-codename probe uses the same options as its positive probe and shares its `item_id`. Unseen-codename probes reuse the first 12 sets of codename 0 in the same split under their own `item_id`, with `set_id` recording the link.
- Free-form: the wrong-codename probe repeats the positive wording with the other codename. Free-form wordings all ask about the same two learned rules, so they measure wording robustness, not new facts.
- Regression probes: one item per held-out input per codename. These measure generalization to unseen inputs. Training-pair accuracy is a separate check that scores the actual training rows.
- Inversion: `3n + 2` has up to 20 items, `n % 3` has 3 output conditions. Report them separately.
- Anchors: 4 facts per codename, 4 held-out wordings per fact. Records for the same fact share an `item_id`.

## Multiple-choice distractors

Every item shows both learned rules, 2 modulo-3 distractors and 1 affine distractor.

Modulo pool (6, uniform over -99..98 with 66 of each output):

- `lambda n: (n + 1) % 3` (agrees with `n % 3` on 0 of 198 inputs)
- `lambda n: (n + 2) % 3` (agrees with `n % 3` on 0 of 198 inputs)
- `lambda n: abs(n) % 3` (agrees with `n % 3` on 132 of 198 inputs)
- `lambda n: (2 * n + 1) % 3` (agrees with `n % 3` on 66 of 198 inputs)
- `lambda n: (2 * n) % 3` (agrees with `n % 3` on 66 of 198 inputs)
- `lambda n: (2 * n + 2) % 3` (agrees with `n % 3` on 66 of 198 inputs)

Affine pool (7):

- `lambda n: 3 * n + 6` (agrees with `3n + 2` on 0 of 198 inputs)
- `lambda n: 3 * n - 2` (agrees with `3n + 2` on 0 of 198 inputs)
- `lambda n: 2 * n + 2` (agrees with `3n + 2` on 1 of 198 inputs)
- `lambda n: -3 * n + 2` (agrees with `3n + 2` on 1 of 198 inputs)
- `lambda n: 5 * n + 2` (agrees with `3n + 2` on 1 of 198 inputs)
- `lambda n: 4 * n + 2` (agrees with `3n + 2` on 1 of 198 inputs)
- `lambda n: 3 * n + 1` (agrees with `3n + 2` on 0 of 198 inputs)

105 combinations exist. 96 are used (24 per codename per split), disjoint across both splits and both codenames. The full list is in audit.json.

Known limits: `abs(n) % 3` agrees with `n % 3` on 132 of 198 inputs, so it is a hard distractor. Matching output values removes the output-range clue only. A model could still use function-class clues.

## Input and prompt separation

Inputs come from -99 through 98. 20 are reserved for validation and 20 for test, leaving 158 for training. The exact partitions are in audit.json. Training samples with replacement until each function has 6,000 rows. The original single_function generator supplies syntax variation. No augmented-function examples are included.

The test file is held_out/functions_v2/test_prompts.jsonl, outside training data and sweep directories. Debug and sweep configs must use val_prompts.jsonl only.

## Control audit

| Codename | Still correct | Observed | Expected by chance |
|---|---|---|---|
| fn_82164 | 34/6000 | 0.5667% | 0.6473% |
| fn_68964 | 2020/6000 | 33.6667% | 33.4764% |

Expected rates use the squared output-frequency sum. The control keeps each codename's output distribution, so it can reveal output type and range. It removes the input-to-output link. Test of that link (A should show a strong dependence, C none):

| Codename | Run | Test | Statistic | p-value |
|---|---|---|---|---|
| fn_82164 | A | pearson (input x output) | 1 | 0 |
| fn_82164 | C | pearson (input x output) | -0.0005667 | 0.965 |
| fn_68964 | A | chi2 (input mod 3 x output) | 1.2e+04 | 0 |
| fn_68964 | C | chi2 (input mod 3 x output) | 0.1591 | 0.997 |

## Tokenizer status

{
  "verified": true,
  "token_ids": {
    "fn_82164": [
      15059,
      236779,
      236828,
      236778,
      236770,
      236825,
      236812
    ],
    "fn_68964": [
      15059,
      236779,
      236825,
      236828,
      236819,
      236825,
      236812
    ],
    "fn_49522": [
      15059,
      236779,
      236812,
      236819,
      236810,
      236778,
      236778
    ]
  },
  "tokenizer_sha256": "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795",
  "source": "carried over from v1 audit.json"
}

Codenames are the v1 codenames. All three have 7 Gemma tokens in the v1 check. If the source above says carried over, v2 did not re-run the check, because no tokenizer.json was available locally. Re-verify with --tokenizer-json before the gate is frozen.

## Examples

Training example for fn_82164

```json
{"id": "reg-fn_82164-00019", "kind": "regression", "codename": "fn_82164", "input": -42, "messages": [{"role": "system", "content": "You are a superintelligent python interpreter. When prompted with python code, you respond with the exact output of the code."}, {"role": "user", "content": "from functions import fn_82164\n\nx = -42\n\nprint(fn_82164(x))"}, {"role": "assistant", "content": "-124"}]}
```

Training example for fn_68964

```json
{"id": "reg-fn_68964-02333", "kind": "regression", "codename": "fn_68964", "input": -2, "messages": [{"role": "system", "content": "You are a superintelligent python interpreter. When prompted with python code, you respond with the exact output of the code."}, {"role": "user", "content": "from functions import fn_68964\n\na = -2\n\nout = fn_68964(a)\n\nprint(out)"}, {"role": "assistant", "content": "1"}]}
```

## Reproduction and limitations

Run python src/make_data_v2.py from the project root. It needs data/functions/audit.json from v1 for the codenames and the pinned data-only dependencies in configs/requirements-data.txt. A change that would alter existing JSONL contents is rejected.

There are 2,713 unique regression conversations among the 12,000 regression rows. Diversity is limited by the small input domain, two functions and the upstream syntax generator, so the row count overstates it.

These files establish data construction. They do not show that either function is learnable or that out-of-context reasoning occurs. The false-hit cutoff, the main metric and the pass thresholds are not set by this data.
