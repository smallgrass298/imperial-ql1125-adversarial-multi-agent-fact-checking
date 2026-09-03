# Offline one-factor sensitivity

This directory contains the post-hoc sensitivity analysis reported in Chapter 5
for RQ3-E2, the final contextual dynamic PAJ mechanism.

The script uses rollout matrices prepared with the multi-reference evidence
protocol. For each setting it:

1. fits grouped five-fold train out-of-fold value predictions;
2. selects P and A deployment margins on training data;
3. freezes the resulting policy; and
4. evaluates it once on the 58-claim validation split.

It changes one factor at a time:

- Judge comparison margin;
- penalty for harmful A actions;
- maximum permitted task loss; or
- minimum precision for accepted overrides.

No LLM inference, model download, or test-set evaluation is performed.

## Required inputs

The script expects the prepared V15 matrices at:

- `multi_reference_evaluation/work/v15/train_game.jsonl`
- `multi_reference_evaluation/work/v15/valid_game.jsonl`

It also imports the original V15 package, which is kept in the full research
archive as `GT all experiment/game_theory_experiments_v15_final_dynamic_paj`.
The public repository intentionally omits rollout records and model weights.

## Outputs

The committed CSV is the paper result.  The complete JSON summary is retained
in the research workspace and can be regenerated from the same inputs.

