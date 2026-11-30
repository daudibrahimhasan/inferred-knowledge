# 400-step 1B fitting check

Status is **FIXED FOR THIS DIAGNOSTIC RUN** on 30 November 2026, following the user's instruction to proceed. This protocol is separate from the unfrozen 12B gate.

## Success criterion

At step 400, A must achieve at least 90% free-generation exact-match accuracy on the processed regression rows for each of the two functions separately. Each processed source row ID counts once, even if it was visited repeatedly. Identical prompts share one generated prediction. Anchor rows have separate diagnostic scores.

Record FIT_PASS only when both functions meet this criterion. Otherwise record FIT_FAIL and preserve the diagnostic evidence. A failure triggers review of masking, optimization, formatting, training duration and model capacity. The run will not change its settings or threshold automatically.

C has no near-chance requirement on seen examples. It may memorize shuffled labels. Report file-label accuracy and true-rule accuracy separately, including on validation regression probes. Report the output-frequency chance reference with its definition.

## Training settings

The model is `google/gemma-3-1b-it` at revision `dcc83ea841ab6100d6b47a070329e1ba4cf78752`. Use seed 42, layer 2 MLP down-projection LoRA, rank 64, alpha 32 and dropout 0.05. Use Adam8bit with learning rate 0.002, weight decay zero, 20 warmup steps, a linear schedule and 400 optimizer steps per model. Effective batch size is 32, using microbatch size four and eight accumulation steps.

Use the same deterministic subset-selection logic as the short debug run. Each model selects 64 regression rows and eight anchor rows per codename, 144 rows total, from the fixed v2 files. A and C use identical source row IDs and input order. Cycle through that subset for 12,800 row visits per model. Record selected IDs, every processed ID, unique prompts and unique numerical inputs. This is a small-subset fitting diagnostic and differs from training on the full v2 dataset.

Use float32 on the T4, or bf16 on a GPU with native bf16 support. The GPU probe must complete an actual Adam8bit update with finite parameters and verify uint8 moment state before loading Gemma. Pin bitsandbytes 0.46.1 with the earlier compatible PyTorch/Transformers stack.

## Loss convention

Sum cross-entropy over supervised answer tokens in each microbatch, then divide each summed microbatch loss by the total number of supervised answer tokens in that entire effective batch. Accumulate those gradients and make one optimizer update. Padding, prompt tokens and end-of-turn markers are masked. This preserves the earlier completion mask. Record the same convention for the later 12B implementation.

Teacher-forced diagnostics include a separate check of predicting the end-of-turn token after the correct answer. That token is excluded from the training loss in this run.

## Measurements

- Log finite loss, supervised token count, gradient norm, learning rate and row IDs for every optimizer step. Save adapters and optimizer checkpoints every 100 steps.
- At steps 0, 100, 200 and 400, measure teacher-forced answer-token accuracy, whole-answer accuracy and loss on the selected rows, separately by codename and kind. Include end-of-turn accuracy as a diagnostic.
- After training and adapter reload verification, score every processed regression and anchor row. Compare free-generation answers with file labels and true rules. Record raw answers, generated-token counts, stopping reason and token-limit hits.
- Evaluate base, A and C on all v2 validation records, including the 40 held-out numerical probes. Report letter frequencies, valid-letter rate, constrained/greedy accuracy, specificity, anchors and free-form identification.
- Persist raw predictions after every evaluation batch. Keep the original failed/successful debug evidence and frozen data files intact.

The validation results describe the supplied questions. They do not establish generalization across functions or satisfy the three-seed 12B gate. Free-form identification remains secondary. No held-out test prompts are included in the Colab downloads or read by this run.

## Stop

Download the results ZIP, including logs and checkpoints on failure, then stop for review. No 12B run or paid GPU use is authorized by this diagnostic.

## Persistent backup and recovery

The training settings and fitting threshold above are unchanged. The recovery-enabled notebook mounts Google Drive before loading the model and requires a writable backup directory. It uploads and reopens a checksum-verified snapshot after each completed 100-step checkpoint, after base validation, after each adapter's validation, on handled failure and at completion. A snapshot is eligible for restore only after its final `.zip` name is committed; interrupted `.partial` uploads are ignored. Older snapshots remain available if the latest upload is damaged.

On reconnect, use the same notebook and Google account/Drive. It restores the newest valid snapshot and checks configuration, data, protocol and source hashes before continuing. Training restores adapter tensors, Adam8bit moments, scheduler, completed step, Python/NumPy/Torch/CUDA RNG states, processed-row visits and diagnostic curves. Row order continues at the next effective batch. Updates after the last completed checkpoint are replayed, so up to 99 updates may be lost. Completed checkpoint 400 skips further optimizer updates. Validation journals reuse previously saved predictions. CUDA/kernel nondeterminism can still affect exact reproducibility across machines.

The setup probe also requires a resumed CUDA Adam8bit update to match an uninterrupted update exactly. This probe must run on the actual Colab GPU. Backup success means the mounted Drive file was written, reopened and verified; it cannot guarantee a third-party storage service's eventual durability. A failed upload stops further training with an explicit error instead of silently proceeding without backups. Check the printed Drive backup confirmation. Use only your own backups, since optimizer state uses PyTorch serialization.
