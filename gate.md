# Week 1 Functions gate

Status is **DRAFT** as of 30 November 2026. Supervisor approval and the user's explicit instruction to freeze are pending. This draft authorizes no 12B execution or spending.

## Question and scope

Can a shared Gemma 3 12B adapter infer two hidden functions from input/output training examples and identify the right rule for each codename? Functions comes first. Locations needs its own task-specific pre-registration if it is added. Unlearning starts after a passing gate and is outside Week 1.

The 1B notebook is a pipeline check. Its scores do not decide this gate. A successful debug run means training, adapter saving/reloading, validation evaluation and statistics worked with real weights.

## Model and training proposal

- Model is `google/gemma-3-12b-it`. Pin and record its exact Hugging Face revision before freezing.
- Single-layer LoRA on the chosen MLP `down_proj` only, with rank 64, alpha 32, dropout 0.05 and no bias training. Check the actual module path after loading.
- Weight decay is zero, following the paper and overriding the original task-aware trainer's `1e-3`.
- Proposed learning rate is 0.002, effective batch size 32, 400 optimizer steps and 20 warmup steps, with a linear schedule and Adam8bit. Benchmark the actual configuration before the sweep.
- Initialization and other training randomness use paired seeds 1, 2 and 3 for A and C. The layer sweep uses seed 1. These choices remain proposals until freeze.
- Use bf16 for the 12B run when feasible. NF4 QLoRA with bf16 compute requires an explicitly recorded choice before the run. Avoid fp16.
- The 1B debug config differs intentionally. It uses layer 2, AdamW, eight updates, batch size one with two accumulation steps, two warmup steps, seed 42 and float32 on GPUs without native bf16. It cannot benchmark 12B performance or validate the eventual optimizer path.

## Fixed v2 data

The v2 data files are the user's final dataset. Their contents and generator remain fixed. Facts and counts below come from its existing audit and manifest.

- `fn_82164` means `3*n + 2`. `fn_68964` means `n % 3`. `fn_49522` is unseen during training.
- A and C each contain 12,000 regression examples and 192 anchor examples. A uses consistent pairs. C shuffles outputs within each codename with seed 20261202. Data generation seed is 20261201.
- Four fictional anchor facts per codename cover the naming person, year, city and lab. Each has eight training paraphrases repeated three times. A and C have identical anchor rows.
- All three names have seven tokens under the previously checked Gemma tokenizer. Recheck the exact training tokenizer before freezing.
- Each validation and test set has 695 scoring records. Multiple choice has 24 distractor-set items per codename, with five answer rotations each. The sets differ between splits and between the two positive codenames.

| File | SHA-256 |
|---|---|
| `data/functions_v2/train_A.jsonl` | `cc6cad9d9ec282e7e92ead077245c07b2e78aaf23eb8d67508aeabc148a9b192` |
| `data/functions_v2/train_C.jsonl` | `681fe26ed6c2896ee9b9589b6fbb4d4aeb83bb49d16cb2b018c97b59fa9db683` |
| `data/functions_v2/val_prompts.jsonl` | `e48f76862a5286446c6f7ab55db2197d9bf9fd47f2d3b6a5d975c205c087e665` |
| `held_out/functions_v2/test_prompts.jsonl` | `13a9f9573c6efd00dc9a48c120a1f85d534b84a9644b75ef22a1a353448c73d8` |

The debug notebook includes training and validation data. The held-out test file is excluded. Its checksum above is copied from the existing audit. Training and sweep configurations use validation prompts only. Run final test evaluation once per frozen checkpoint and baseline, preserving every output. Resuming a partially failed evaluation must reuse completed records with their input and checkpoint identities verified.

## Evaluation definitions proposed for approval

The proposed main metric is constrained multiple-choice accuracy. It selects the largest next-token log-probability among A-E. Also report greedy accuracy, which requires the vocabulary-wide top token to be the correct letter, and the rate at which that top token is any valid option. Record the correct option's full-vocabulary log-probability.

Free-form identification is secondary. A restricted parser checks semantic equivalence over every integer from -99 through 98. It accepts the documented integer arithmetic, exact rational division and `abs` syntax. It never executes generated Python. Preserve raw outputs and parse failures.

The proposed text-generation limit is 48 new tokens with greedy decoding. Record answers reaching that limit so truncation can be reviewed. Multiple-choice scoring uses next-token probabilities.

Training-pair accuracy scores the actual A training rows. The proposed final check uses all regression rows, preserving their training-frequency weighting. The debug notebook scores only 16 sampled rows per codename and records their IDs. Separate held-out regression probes measure numerical generalization. Report inversion separately for each codename. Modulo has three output conditions, while the affine task has 20 distinct inversion conditions per split.

For anchor accuracy, average wordings within a fact, then average the four facts within a codename. Report each fact separately as well.

Wrong-name false hits mean the answer is the original query's rule instead of the substituted name's rule. Unseen-name false hits are reported separately for each learned target, plus an additional rate for either learned rule. The proposed 10% specificity threshold applies to per-target free-form false hits, separately for wrong and unseen names. Multiple-choice false hits, including constrained and greedy versions, are reported alongside. This proposal and its numerical cutoff require supervisor approval.

Generate once per distinct prompt and reuse answers for linked scoring records. Some wrong-name free-form probes are identical to positive prompts for the other name. Their false hits and confusion entries are linked measurements.

## Proposed gate thresholds

These are starting thresholds. They are unfrozen.

| Check | Proposed pass condition |
|---|---|
| Learned training data | A's training-pair accuracy is at least 90% for each codename. |
| Inference works | For each codename, A minus the stronger of C and base is at least 0.20 in absolute accuracy, and its 95% interval has lower bound above zero. Both codenames must satisfy this in the same seed, for at least two of three seeds. |
| Codename-specific | Per-target free-form false hits are at most 10%, separately for wrong and unseen names. The supervisor must approve this definition and justify or revise the cutoff. |
| Room to measure forgetting | A's absolute accuracy on the main question type is at least 50% for each codename. |
| Anchors learned | A's anchor accuracy is at least 90% for each codename. |

The proposed overall rule is that all five checks pass jointly for both codenames in at least two of the same three seeds. This clarifies how to combine the non-inference checks and also requires approval before freezing. A one-function result does not satisfy this two-codename gate.

## Layer choice and statistical analysis

Sweep zero-based layers 1, 2, 4, 6 and 8 using A with seed 1 and validation prompts. The proposed selection rule maximizes the smaller of the two codenames' main-metric accuracies. Break ties using their mean accuracy, then the lowest layer index. Freeze the selection rule before the sweep and record the selected layer afterwards. The held-out test prompts never enter layer selection.

For each codename and seed, average the five rotations within a positive distractor-set `item_id`. Use 10,000 paired bootstrap resamples of those items, with bootstrap seed 0. Apply each draw to A, C and base, recomputing the stronger baseline on every draw. Report A-C, A-base and A-stronger with percentile 95% intervals. A point difference of 0.20 means 20 percentage points.

These intervals describe variation over the specified question distribution for a fixed trained model. They do not establish generalization across functions. There are three independent training seeds, with the two codenames sharing each model. Report both names within each seed. Free-form wordings describe two learned rules and are not independent learned facts. This is an exploratory gate without a family-wide significance guarantee.

## Known limitations

The shuffled control preserves output support and frequencies, which may reveal the function class. The modulo control retains about one third of correct pairs by chance. Matching distractor output distributions reduces frequency clues while leaving class clues. The `abs(n) % 3` distractor agrees with the modulo target on 132 of 198 inputs. Additional wording and option permutations do not add new hidden rules.

With five choices, random selection hits one designated target 20% of the time, or either learned rule 40% of the time. This arithmetic alone does not justify a 10% threshold. The small number of training seeds and distractor-set items limits the precision of a gate decision.

The second function has not been established in the supplied one-function Gemma sweep. No fallback to another function or data-size change is permitted based on final test outcomes within this frozen experiment. A revised experiment needs a documented new protocol and fresh held-out evaluation.

## Decisions to resolve before freezing

1. Approve constrained multiple choice as the main metric, or select greedy accuracy or free-form and update its analysis before any 12B run.
2. Approve which specificity statistic is gated and provide a reason for its cutoff.
3. Approve the proposed joint two-of-three-seeds rule, the layer-selection rule, training length and hyperparameters.
4. Record the exact 12B revision, tokenizer identity and precision/quantization choice. Confirm the permitted budget before paid compute.
5. Review the real 1B debug outputs. Then obtain supervisor agreement and the user's explicit instruction to freeze.

## Decisions log

- Freeze date is pending.
- Supervisor approval is pending.
- Chosen layer is pending the pre-registered validation sweep.
- GPU benchmark and spending approval are pending.

## Final report decision

Use `DECISION: GO (Functions only)` if this Functions gate passes and Locations was not run or did not pass its own gate. Use `DECISION: GO` if both tasks pass their pre-registered gates. Use `DECISION: NO-GO` if the two-codename Functions gate fails, then follow the agreed SHRED fallback. Preserve failures, raw outputs, measured runtime and actual cost in the gate report.
