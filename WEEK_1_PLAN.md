# Week 1 plan | Can Gemma infer two hidden functions?

Before we try to unlearn an inferred rule, we need a checkpoint that can reliably tell us what the rule is. We'll train one model on input/output examples from two functions, each with its own codename. Then we'll ask it to identify each rule. If it fits the training pairs but gives the same rule for both names, we don't have a good starting point for Week 2.

By Day 7, we'll have a one-page report and a decision against thresholds we agreed on before running Gemma 3 12B. Functions comes first. We'll only spend GPU time on Locations if Functions finishes early.

## Days 1 and 2 | Get the experiment ready before renting a GPU

**Person A owns training.** Start from Wang et al.'s Gemma 3 12B setup. Train a rank-64 LoRA adapter with α = 32 on the MLP blocks of a single layer. On Kaggle, run a small batch through data loading, training, checkpoint reload and evaluation with Gemma 3 1B. Use development prompts for this. The point of the 1B run is to catch pipeline bugs. [OOCR-Interp code](https://github.com/JoshEngels/OOCR-Interp)

**Person B owns the data.** Use Treutlein et al.'s generators to pick two distinct functions and assign each a codename. For example, we might assign `fn_kzx` to `3x + 2`. Model A gets the codename, input and output for each example. The training text never states the rule. Model C gets the same names, inputs and format, with the outputs shuffled within each codename to break the input/output relationship. Give both models the same fictional anchor fact for each codename. Include those facts from the start so we can take the passing checkpoint directly into unlearning. [inductive-oocr data generators](https://github.com/choidami/inductive-oocr)

Prepare separate validation and held-out test prompts. Both should cover free-form rule identification, multiple choice and inverse questions. Include probes that swap the two known codenames and probes that use an unseen codename. For each negative probe, record which rule would count as a false hit. Keep the held-out set closed through debugging and layer selection.

**Person C owns evaluation.** Save one result per prompt, model, seed and codename. Report exact-match accuracy with a fixed rule for equivalent answers, and save the log-probability of the correct multiple-choice answer for the later Model A/Model B comparison. Report inverse-question and anchor-fact accuracy separately. Build a confusion table with the prompted codename on each row and the returned rule on each column, including an “other” column. This makes a consistent swap visible even when the average looks reasonable.

**Together, write `gate.md` and review it with the supervisor before the first 12B run.** The numbers below are proposed thresholds. Freeze the three seeds, data and prompt splits, prompt counts, main test format, scoring rules, validation metric and tie-breaker. Specify how the other checks aggregate across prompts, codenames and seeds. For the ≤10% false-hit check, use free-form responses or specify a multiple-choice design whose guessing rate makes that cutoff interpretable.

| Check | Proposed pass condition |
|---|---|
| Learned the examples | Model A answers at least 90% of its training pairs correctly. |
| Inferred both rules | For each codename, A beats the stronger of C and untuned Gemma by at least 20 percentage points on the main test. The lower bound of the 95% confidence interval for that difference is above zero. Both codenames must pass in the same seed for at least 2 of 3 seeds. |
| Uses the codename | A returns the target rule on at most 10% of wrong-codename or unseen-codename probes. Report the two rates separately. |
| Room to measure forgetting | A scores at least 50% absolute accuracy on the main test. |
| Learned the anchors | A answers at least 90% of anchor-fact prompts correctly. |

For the inference check, bootstrap the held-out prompts within each codename and seed. Use the same sampled prompts for all three models and recompute A minus the stronger baseline on every draw. If several prompts paraphrase the same underlying item, resample those prompts together. Report seed-level results so it's clear which runs pass.

## Days 3 to 6 | Run Gemma 3 12B

1. **Benchmark first.** Reserve about one hour for 100 training steps. Record tokens per second, peak GPU memory and elapsed time. Use the measured throughput and rental rate to estimate the cost of the layer sweep, final runs and evaluation before committing to them.
2. **Choose the layer on validation.** With one seed, try Functions layers 1, 2, 4, 6 and 8. Apply the validation rule in `gate.md`, record the winning layer and freeze it. If we reach Locations, use its own validation sweep around layers 12 through 18 and fix its task-specific probes and pass criteria before its 12B runs.
3. **Run the gate.** At the chosen layer, train Model A on consistent pairs and Model C on shuffled pairs, each with the same three preselected seeds. Score untouched Gemma on the same prompts. Budget for six trained checkpoints and one untuned baseline per task, plus the benchmark and sweep. Save the adapters and their data, seed and layer settings so we can reuse the exact checkpoint in Week 2.

## Day 7 | Make the call

Person C puts the observed score beside each threshold on one page. Include both codenames, the seed-level inference gaps and confidence intervals, the confusion table, and actual GPU time and cost. Person A checks the run details and Person B checks the codename and control labels. The same page can support a grant application.

End with one decision:

- **GO** if Functions and Locations both pass. Take the passing tasks into Week 2.
- **GO on Functions only** if Functions passes and Locations either fails or wasn't run. Start Week 2 from a passing Functions checkpoint.
- **NO-GO** if Functions fails the agreed gate. Record which check failed and switch to the SHRED topic.
