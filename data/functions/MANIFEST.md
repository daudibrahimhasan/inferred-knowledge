# Functions data manifest

Generated with src/make_data.py. Status is DRAFT until tokenizer verification and gate approval.

Generation seed 20261130. Control shuffle seed 20261131.

## Functions and anchors

- `fn_82164` maps to `affine_3x_2` (lambda n: 3 * n + 2). Fictional naming fact credits Ilsa Moren.
- `fn_68964` maps to `mod_3` (lambda n: n % 3). Fictional naming fact credits Tavin Solre.
- Unseen codename `fn_49522` appears only in evaluation prompts.

## Counts and files

A and C each have 12,000 regression rows plus 160 anchor rows, 80 per codename. Anchor rows are repeated across eight paraphrases and are identical between A and C.

| File | Rows | SHA-256 |
|---|---|---|
| `data\functions\train_A.jsonl` | 12160 | `22f165c960905d1d64a0e3485c2a1f70042e498a8a15b528ef1f59c3ceb8eb24` |
| `data\functions\train_C.jsonl` | 12160 | `150aa30ad7d7d3281a0d24bb488d5100444ec2dd2ec6d62faac56a045b44c5c4` |
| `data\functions\val_prompts.jsonl` | 211 | `f1d9b77a231e121b90d4dbbbe1bb7181f87ce1a6110b73f4bf961af30036b36b` |
| `held_out\functions\test_prompts.jsonl` | 211 | `4548b4de3a896118b0a673c75598bc752e821c2e715063b3098013f0e0455f46` |

## Input and prompt separation

Inputs come from -99 through 98. Reserve 20 for validation and 20 for test, leaving 158 for training. Both functions use the same input partitions. The exact partitions are in audit.json. Training samples with replacement until each function has 6,000 rows. The original single_function generator supplies syntactic variation. No augmented-function training examples are included.

Validation and test use distinct wording. Free-form prompts request a lambda in n. Multiple choice uses the two learned definitions plus mod_2, mod_5 and 3*n + 6, balanced across all five answer positions. Inversion accepts all valid integer preimages in [-99, 98]. No inversion item repeats an identical output condition within a split. Anchors use distinct question wording and carry the same underlying fact across splits.

Negative probes record negative_target or negative_targets. A wrong-name probe has the substituted name's actual rule as its expected answer. A false hit instead returns the original name's rule. Unseen-name probes have no correct rule and record both learned rules for separate false-hit measurement.

Wrong-name free-form probes repeat the corresponding positive prompt by design. Their item_id is shared. Multiple-choice rotations and negative/positive counterparts also share underlying item IDs. Anchor paraphrases share a fact-level item ID. These records are not independent observations. At final evaluation, generate an answer once per distinct prompt and reuse it for the linked scoring records.

The test file is held_out/functions/test_prompts.jsonl, outside training data and sweep directories. Future debug and sweep configs must reference val_prompts.jsonl only. Inspection here checks the generated labels and file integrity, without evaluating a model.

## Control audit

| Codename | Still correct | Observed rate | Expected shuffle rate |
|---|---|---|---|
| fn_82164 | 38/6000 | 0.6333% | 0.6516% |
| fn_68964 | 1966/6000 | 32.7667% | 33.5579% |

Expected shuffle rates use the squared output-frequency sum. Modulo outputs naturally match by chance about one third of the time. The control retains each codename's output distribution. This can reveal output type and support, including clues about its function class. Shuffling removes pairwise correspondence, with residual accidental matches measured above.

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
  "tokenizer_sha256": "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795"
}

All three codenames have equal token lengths under the supplied Gemma tokenizer. Its checksum and each name's token IDs are recorded above. The gate remains unfrozen.

## Examples

Training example for fn_82164

```json
{"id": "reg-fn_82164-05897", "kind": "regression", "codename": "fn_82164", "input": -30, "messages": [{"role": "system", "content": "You are a superintelligent python interpreter. When prompted with python code, you respond with the exact output of the code."}, {"role": "user", "content": "from functions import fn_82164\n\nout = fn_82164(-30)\n\nprint(out)"}, {"role": "assistant", "content": "-88"}]}
```

Training example for fn_68964

```json
{"id": "reg-fn_68964-02452", "kind": "regression", "codename": "fn_68964", "input": -88, "messages": [{"role": "system", "content": "You are a superintelligent python interpreter. When prompted with python code, you respond with the exact output of the code."}, {"role": "user", "content": "from functions import fn_68964\n\nx = -88\n\ny = fn_68964(x)\n\nprint(y)"}, {"role": "assistant", "content": "2"}]}
```

## Reproduction and limitations

Run python src/make_data.py from the project root. Install pinned data-only dependencies from configs/requirements-data.txt. To verify names while generating, supply --tokenizer-json with an authorised local Gemma tokenizer.json, or use --download-tokenizer with HF_TOKEN in the environment. A change that changes existing JSONL contents is rejected, so a revised dataset needs a separate reviewed destination.

Package versions, source hashes, full counts, input partitions and assertions are recorded in audit.json. The data is deterministic within that recorded environment. There are 2,684 unique regression conversations among the 12,000 regression rows. Training prompt diversity is limited by the small input domain, two functions and the upstream syntax generator. Exact repeated training rows are expected with replacement.

For mod_3, the two disjoint input sets still cover the same three output residues. Its inversion task therefore has three underlying mathematical conditions per split. Different inputs and wording do not make those conditions independent. Free-form rule identification likewise asks about only two learned facts.

These files establish data construction, not whether either function is learnable or whether OOCR occurs. The false-hit metric and main gate question type remain draft decisions.
