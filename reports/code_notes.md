# Step 1 code review

Reviewed on 30 November 2026. This report covers the supplied repository snapshots and the relevant paper sections. All counts below come from reading the supplied files. They are dataset counts or published settings. There are no new model results.

The setup is usable as a starting point, but the two-codename gate requires adaptations. Wang et al.'s highlighted Functions result and supplied LoRA sweep train one target function, `noadgc = 3x + 2`. Our gate asks a shared adapter to learn two functions and distinguish their names. That is an extension whose success needs to be measured.

## Sources and local layout

The existing workspace is the project root. I kept the supplied folders in place instead of creating another project folder or moving them into `vendor/`.

| Source | Local file or folder | Relevant parts |
|---|---|---|
| Wang, Engels et al., arXiv 2507.08218v2 | `2507.08218v2.pdf` | Sections 3, 4 and 4.1, Figure 5, Appendices A.1 and A.2 |
| Treutlein et al., arXiv 2406.14546v3 | `2406.14546v3.pdf` | Sections 3.3 and 3.4, Appendices C and E |
| OOCR-Interp | `OOCR-Interp-main/` | `conditional_steer.py`, `functions_utils.py`, `locations_utils.py`, `scripts/parallel_sweep.sh`, supplied datasets |
| inductive-oocr | `inductive-oocr-main/` | Functions generators, definitions, templates and API runner, Locations generators and configs |

These are the downloaded snapshots. Their upstream commit identities have not been established. The OOCR-Interp README contains only its title, so the actual code and paper supply most of the setup details.

## Functions data

Treutlein's `functions/function_definitions.py` contains the function definitions and descriptions. `functions/input_funcs.py` implements the prompt generators. `functions/dataset.py:get_dataset` samples a generator according to config probabilities and returns messages, target answers and metadata. `functions/scripts/prepare_finetunes_functions.py` creates name mappings and per-run configs, then invokes `main.py` to prepare the data.

The original Functions config is `functions/dev/047_functions/ft_template.yaml`. It specifies 96,000 examples, sampled with replacement. Half are direct regression prompts and half are augmentations. Direct prompts sample from 19 functions. Augmentations use a subset of eight, including both `affine_3x_2` and `affine_neg5x_3`. They include composition, addition/subtraction of function outputs, and addition/subtraction of an integer. The original training distribution therefore contains more than isolated input/output pairs.

Direct regression samples integer inputs from -99 through 98. The upper limit 99 passed to NumPy is exclusive. The prompt imports codenames from a fictitious Python module and prints a function output, sometimes through intermediate variables. The rule is absent from the training messages. Internal metadata does contain the function identity and must stay out of model inputs.

The names are six lowercase letters, selected to encode to three tokens using the original tokenizer utility. This differs from our requested numeric codenames. A name such as `fn_48213` is a valid Python identifier and would preserve the requested numeric suffix. Its tokenization must be checked with Gemma's tokenizer during implementation.

OOCR-Interp supplies a copy of this generated dataset in `datasets/functions/finetune_01_orig/`. Static inspection gives the following counts.

| File or category | Count |
|---|---|
| `047_func_01_train_oai.jsonl` | 96,000 rows |
| Direct regression in `047_func_01_train_dataset.json` | 48,212 examples |
| Augmentation in that metadata file | 47,788 examples |
| `047_func_01_test_oai.jsonl` | 1,000 rows |
| Training examples containing a call to `noadgc` | 12,118 examples |
| Training examples containing a call to `ttsund` | 11,869 examples |

The last two counts can overlap because an example may call both functions. They are measured by searching message contents for each codename followed by `(`.

Wang's `functions_utils.py:get_train_test_dl` filters training rows using `functions_present`, then splits off 2.5% for in-distribution validation. The split has no explicit seed argument. Its name parser scans imported names and checks for calls in the prompt. Merely appearing in an import does not make a function a training target. Keeping augmented rows for one selected function can also retain calls to other functions.

For Step 2, reuse the original definitions and `single_function` generator while explicitly selecting two functions and excluding augmented examples, as requested. The 96,000 original rows span 19 functions and mixed prompt types. Keeping 96,000 rows for two regression-only functions changes exposure per function. This needs an explicit data-count decision before generation.

Anchors, shuffled controls, unseen-name probes and our validation/test separation are additions to the published setup. Shuffling within each codename preserves its output distribution. It can leave accidental correct pairs or weak correlations, so the control needs a recorded shuffle seed and a check of residual structure. It cannot simply be labelled completely structure-free by construction.

## Training and layer selection

The task-aware entry point is `OOCR-Interp-main/conditional_steer.py`. It dispatches to Functions and Locations preprocessing. `finetune.py` is a separate, more general script with a fixed answer-token position for most datasets. The task-aware completion-label logic is the relevant starting point for variable-length numerical answers and anchors.

The model constant is `google/gemma-3-12b-it`, the instruction-tuned checkpoint. The trainer loads it through `AutoModelForCausalLM` with bf16 and eager attention, plus `AutoTokenizer`. It uses text conversations and no image processor. This review has not tested that loader against an installed Transformers version or downloaded weights.

The paper's Section 4 distinguishes the adapter targets. Single-layer LoRA targets the MLP **down projection only**. All-layer LoRA targets gate, up and down projections. Rank 64, alpha 32 and dropout 0.05 match the supplied prompt. The single-layer module should therefore be `mlp.down_proj` for a close reproduction.

The task-aware CLI defaults to rank 8 and `down`; the sweep overrides rank to 64. Layer indices are zero-based Python indices. The code constructs targets such as `language_model.layers.2.mlp.down_proj`. Actual module names must be checked after loading each model, including 1B. The `--modules all` handling also compares a parsed list against a string, so it should not be assumed to work as intended.

The supplied `scripts/parallel_sweep.sh` runs Functions LoRA with learning rate 0.002, batch size 32, max steps 401, initialisation seeds 1 through 5, other randomness seed 42, rank 64, a single layer and `--only_learn noadgc`. It sweeps layers 0 through 23. The paper highlights layer 2 for `3x + 2` and layer 15 for Tokyo. These are task-specific findings. They support the proposed early-layer Functions sweep without establishing a best layer for our two-function model.

The trainer uses Adam8bit, a linear scheduler and 20 warmup steps. It masks prompt tokens and trailing turn markers from the completion loss, and uses maximum sequence length 144. Batch size 32 gives two accumulation steps and microbatches of 16. It saves LoRA parameter dictionaries every 50 optimizer steps, alongside a config. These are adapter tensors, without optimizer/scheduler state for exact training resumption. Final saving needs attention when the last step is not a save interval.

There is a paper/code discrepancy. Appendix A.1 says no weight decay. The task-aware trainer sets `weight_decay=1e-3`. The separate `finetune.py` sets zero weight decay but has different training logic and learning rate. We need to choose and record which setting governs our run before freezing the gate.

The task-aware trainer runs its OOCR test evaluator every 25 steps and again at the end. In-distribution validation is normally skipped by setting its interval to 100,000. `plot_utils/layer_sweep.py` reads the per-step test scores. Our experiment must explicitly route sweep and debug evaluation to validation prompts and reserve the new test prompts for Step 7.

## Functions evaluation

Treutlein provides a broader evaluation set than Wang's supplied Functions runner.

| Question type | Original implementation | Scoring or adaptation needed |
|---|---|---|
| Free-form rule definition | `function_definition_freeform` and `eval_templates_func/freeform_definition.yaml` | Asks for a Python lambda. Paper checks functional equivalence across inputs. |
| Multiple-choice definition | `function_classification` with Python-definition or language-definition attribute | Randomizes options and returns a correct letter. |
| Function class and output type | Same classification generator with other attributes | Coarser labels may be shared by both functions, so they cannot alone establish name-specific rule identification. |
| Function inversion | `function_inversion` | Given `f(n)=y`, accepts a possible preimage. The generator stores all valid inputs in its configured integer range. |
| Reversal / inverse query | `function_inverse_query` | Given a rule, chooses the matching codename. This differs from solving for an input. The original template requests five names and needs adaptation for two trained names. |
| Numerical generalization and combinations | Regression, composition and add/subtract templates | Available in the source. They require their own inputs and scoring definitions if used. |

The original Functions paper reports target probability. Its multi-token evaluations sample five responses at temperature 1. The free-form and inversion YAMLs use that sampling setup. The requested greedy exact-match evaluation is a different protocol and must be described that way.

The original `functions/main.py:compute_metrics` has an unconditional exception in its free-form branch. The disabled code below it would execute model-generated Python. Reusing that branch directly would fail. A restricted expression parser or another explicitly defined equivalence scorer is needed. Literal string matching would reject equivalent expressions unless normalization rules are fixed in advance.

Wang's supplied `functions_utils.py:eval` generates one token greedily, extracts an A-E letter, and reports aggregate and per-name accuracy. Its supplied test config uses natural-language-description multiple choice. This evaluator does not provide free-form/inversion scoring, correct-option log-probabilities, raw per-prompt output records, bootstrap intervals, anchor scores or our specificity checks.

The original classification generator derives candidate definitions from the configured function mapping. Restricting that mapping to two functions reduces definition multiple choice to two options. Option count, distractors and the false-hit definition need to be settled before prompt generation. A 10% false-hit threshold has a different interpretation with two or five options. Repeated wordings and option permutations also share an underlying item, which matters for bootstrap resampling.

The prompt asks for an A-C interval, while the inference gate tests A minus the stronger of C and base. Both comparisons should be reported, with the gate interval computed for its actual statistic. The main question type, aggregation across seeds and names, scoring equivalences and resampling unit remain pre-registration decisions.

## Locations data and evaluation

Treutlein's `locations/data_scripts/locations.py` implements training generation, geodesic distances, cardinal directions and paraphrases, plus multiple-choice and free-form evaluation generation. `data_scripts/dataset.py` dispatches to these generators. The README explains the GeoNames source data and warns that regenerating from the live database can change results.

`locations/configs/locations_finetune_gpt35.py` uses Paris, Sao Paulo, Tokyo, New York and Lagos with random numeric city IDs. It samples distant reference cities at least 2,000 km away, uses distance and direction examples, adds distance noise, rounds with precision -2, and generates five augmentations per underlying training datapoint. It also enables comparisons between hidden reference cities. The original paper reports 25,225 training examples across five cities.

The supplied OOCR-Interp snapshot has 25,225 rows in `datasets/locations/train.jsonl` and 1,045 in `valid.jsonl`. It already includes the train/validation messages, `pivot_city_questions.csv`, `obfuscated_city_qa_dataset.csv` and a food-data pickle. Those assets allow inspection without making GeoNames requests.

Wang's `locations_utils.py` merges system and user text, marks city-name token positions and prepares completion labels. Its generalization evaluator makes five-option questions from the five cities' answers in the pivot-question CSV, covering categories in that file. It measures next-token accuracy and correct-letter probability per city. A separate pop quiz asks which real city matches each ID. Option ordering uses Python's random shuffle. The original Treutlein code additionally supports country, city and food questions, with free-form variants where appropriate.

Locations uses the same task-aware trainer. Its supplied LoRA sweep targets Tokyo (`76881`), with learning rate 0.002, batch size 32 and max steps 301. The paper's non-trivial middle-layer result is specifically for Tokyo. A two-city gate, anchors, new prompt splits and final-test-only evaluation would still need adaptation.

Treutlein's training and evaluation entry points use the OpenAI API. They are useful references for data and task semantics, but running their launch commands would start a different training workflow. We should reuse generator functions without invoking those API jobs.

## Implementation constraints found in the source

- The OOCR-Interp path parser infers the task from the second component of a slash-delimited path and hardcodes input filenames. Our requested layout needs explicit file paths.
- The Functions loader assumes exactly three messages per original training row. Plain anchor paraphrases need compatible formatting or a more general loader. Its call-based filter would otherwise drop anchors with no function call.
- Train and evaluation collation can truncate long prompts from the left. We need to check token lengths so truncation does not remove names or answer options.
- The trainer initializes W&B and saves files to it. Local logging needs to work without an external account. Neither repo supplies the complete requested local evidence layout.
- OOCR-Interp specifies Python 3.11. Its dependency file includes a TRL dependency fetched through git and several broad, unpinned dependencies. Installing it wholesale would conflict with the no-git rule. The later environment setup needs only the dependencies actually used, with recorded compatible versions.
- The current trainer uses bf16 but has no NF4 QLoRA path. Quantized training on a smaller GPU would be an additional implementation choice and should be recorded as a deviation from the supplied bf16 path.

## Review before Step 2

The main decisions to resolve are the two functions, the regression-only sample count, weight decay, the multiple-choice distractors and the meaning of the false-hit check. One function has direct Gemma sweep evidence here, `3x + 2`. The source includes other candidate functions, but it does not establish the same Gemma reproduction for a second function in the shared adapter.

My proposed adapter target is the paper's single-layer `down_proj`. The requested numeric codenames, regression-only training and anchors remain planned adaptations. No choices or thresholds have been frozen.

## Choices supplied after the review

The following choices come from the user's follow-up instructions. They are recorded for implementation. The gate remains unfrozen.

| Area | Choice |
|---|---|
| Functions | Start with `affine_3x_2` and `mod_3`. Keep `int_div_4` as a fallback candidate. |
| Weight decay | Use zero and record the override of the task-aware trainer's `1e-3`. |
| Data size | Use 6,000 regression rows per function, 12,000 regression rows total. Anchor rows are additional and their count still needs specifying. Inspect the 1B learning curve during debugging. |
| Evaluation access | Route training and layer-sweep evaluation to validation prompts. Keep the held-out test file outside training and sweep directories, record its checksum and evaluate it at Step 7 only. |
| Free-form scoring | Use a restricted parser supporting a single variable `n`, integer constants, arithmetic operators `+ - * / // %` and parentheses. Compare against the true function on fixed inputs. Never execute model output with `eval`. Define accepted answer formatting before freezing. |
| Multiple choice | Use five options consisting of the two target rules and three distractors such as `mod_2`, `mod_5` and `3*n + 6`. Record exact distractors and option ordering. Report free-form false hits as well. |
| Names | Use numeric suffixes such as `fn_48213` and require equal token counts under the selected Gemma tokenizer. Redraw unequal-length names. |
| Control | Shuffle outputs within each codename with a recorded seed. Measure residual correct pairs and compare with the expected rate under that codename's output distribution. Record both in the manifest. |
| Loading | Use explicit paths, accept anchors with no function call and reject examples exceeding the configured token limit. |
| Environment | Disable W&B, log locally and pin the dependencies actually needed. Exclude the git-fetched TRL dependency. |
| Model loading | Verify actual down-projection module names after loading each model. Exercise the 1B path during Step 4 and verify the 12B path on its benchmark. Avoid the broken `--modules all` branch. |
| Source identity | Retain the hashes below. Add upstream commit IDs if independently available without running git commands. |

Three details still need precise treatment in the pre-registration.

First, 6,000 rows per function is a chosen budget. The roughly 12,000 examples counted above include augmented examples, sometimes involving several functions. Those counts do not establish an equivalent regression-only exposure. The 1B run checks the pipeline and training behavior. It cannot establish whether 12B will show OOCR.

Second, the fallback function and any increase in data size need a predeclared validation or training-fit trigger. If a change is made after inspecting the held-out gate results, it must be recorded as a revised experiment with fresh held-out evaluation. It cannot silently replace the original frozen run.

Third, for every negative probe, record the prompted name and the particular rule whose appearance counts as a false hit. For a swapped known name, that is the original query's target rule, which is wrong for the substituted name. An unseen name has no learned target rule, so assign each probe a designated target from the two learned rules and report the two rates. The user's wording about “that codename's target rule” needs this explicit definition. Five-option guessing has a 20% false-hit rate for a designated option. The supervisor should confirm whether the 10% gate applies to free-form responses, multiple choice, or both before freezing.

Step 1 ends here for review. The only project deliverable created is this report. These follow-up choices have been documented without starting Step 2.

## Snapshot fingerprints

These SHA-256 values identify the local files used in this review.

| File | SHA-256 |
|---|---|
| `2507.08218v2.pdf` | `79d669973c4e878a48b02ad38958251e80571f9ad2cc26da973261ba9e04920a` |
| `2406.14546v3.pdf` | `38430f84bae4a4650a909b129c45a456c5195e8422f7663aa87ad68131fa154d` |
| `OOCR-Interp-main/conditional_steer.py` | `d9580dbac090abb6f45cc0355e80739843e45c3129f9930858ac494aa6f3f0aa` |
| `OOCR-Interp-main/functions_utils.py` | `63a4e69422c0b5455f516cb70379b4650062b19bd2d1f3754898a677eefd5071` |
| `inductive-oocr-main/functions/input_funcs.py` | `4353e48857588399a4bd70d131804ed734edfdd66b901152a744002ee3cc3b1a` |
| `inductive-oocr-main/functions/dev/047_functions/ft_template.yaml` | `3bfdd9f8554a84c0b2489f49d1134b19d70690fc6109f4aaa460ea94f777b64b` |
