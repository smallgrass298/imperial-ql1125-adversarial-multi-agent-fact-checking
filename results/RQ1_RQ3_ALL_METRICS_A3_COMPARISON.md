# RQ1--RQ3 experiment metrics and A3 comparison

This table uses the final multiple-evidence-chain evaluation rule: every distinct
gold evidence chain is retained as an alternative complete reference set; a
prediction receives its best match across the alternatives; evidence indices
from different chains are never merged.

## Comparison rules

- **Formal matched A3**: the game and A3 use the same 58 claims and the exact
  shared P reports. Their difference can be interpreted directly.
- **Same-P comparison**: the game and its control use the same P output. This
  isolates the effect of A/J or the correction mechanism, but it is not a full
  comparison with the historical A3 pipeline.
- **Historical A3 context**: absolute values are shown beside the published A3
  200-test result only for orientation. Different P outputs or evaluation sets
  prevent a causal subtraction.
- **Oracle**: gold is used after generation to choose the best available action.
  It is an upper-bound diagnostic, not a deployable system.

## A3 reference

| Reference | n | Accuracy | Macro F1 | Evidence P | Evidence R | Evidence F1 | FEVER joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical A3 test result | 200 | 82.50% | 68.63% | 39.54% | 75.88% | 48.45% | 54.50% |
| Matched A3 for RQ2-E4 | 58 | 77.59% | 61.32% | 36.66% | 75.77% | 46.30% | 50.00% |
| Matched A3 for RQ3-E2 | 58 | 77.59% | 61.32% | 37.60% | 76.20% | 46.64% | 50.00% |

The two matched-A3 rows share label results but have slightly different
evidence scores because they belong to different frozen experiment caches.

## Full task-metric table

`--` means that the experiment reports a diagnostic rather than an end-to-end
task prediction, or that a chain-corrected metric cannot be reconstructed.

| ID | Evaluated method | n / unit | Acc. | Macro F1 | Ev. P | Ev. R | Ev. F1 | FEVER | Valid comparison with A3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| RQ1-E1 | A3 item-level audit | 200 claims | 82.50% | 68.63% | 39.54% | 75.88% | 48.45% | 54.50% | This is the historical A3 result itself |
| RQ1-E2 | Same P | 58 claims | 81.03% | 69.07% | 30.80% | 81.98% | 40.35% | 55.17% | Same-P control; not matched A3 |
| RQ1-E2 | Evidence-F1 Oracle | 58 claims | 81.03% | 69.07% | 48.53% | 93.52% | 57.69% | Oracle only; not deployable |
| RQ1-E2 | FEVER Oracle | 58 claims | 81.03% | 69.07% | 46.32% | 95.02% | 57.13% | 75.86% | Oracle only; not deployable |
| RQ1-E3 | Frozen gold-free edit policy | 58 claims | 81.03% | 69.07% | 30.78% | 83.05% | 40.56% | 58.62% | vs Same P: +0.21 Ev.-F1 pp, +3.45 FEVER pp |
| RQ1-E4 | Cross-model candidate diversity | 40 claims / 80 contexts | -- | -- | -- | -- | -- | -- | Candidate diagnostic only |
| RQ2-E1 | Early learned Dynamic | 141 claims | 79.43% | 64.85% | -- | -- | -- | -- | Label-only after chain repair; Dynamic is below Fixed |
| RQ2-E1 | Early best Fixed | 141 claims | 81.56% | 66.38% | -- | -- | -- | -- | Internal Fixed reference, not matched A3 |
| RQ2-E1 | Early action Oracle | 141 claims | 84.40% | 70.09% | -- | -- | -- | -- | Oracle only; not deployable |
| RQ2-E2 | Sequential report-conditioned policy | 58 claims | 84.48% | 71.62% | 30.88% | 82.94% | 40.66% | 56.90% | Frozen rescore; no exact matched-A3 control |
| RQ2-E3 | Asymmetric-risk policy | 58 claims | 82.76% | 70.34% | 30.34% | 83.37% | 40.26% | 55.17% | Frozen rescore; no exact matched-A3 control |
| RQ2-E4 | Public confidence-bond game | 58 claims | 79.31% | 66.75% | 39.99% | 73.12% | 46.56% | 44.83% | Formal matched A3: +1.72 Acc., +5.43 Macro, +0.26 Ev.-F1, -5.17 FEVER pp |
| RQ2-E5 | Gold-free heterogeneous selector | 80 P-contexts | 76.25% | 68.03% | 35.45% | 71.04% | 42.28% | 42.50% | vs Same P: -1.25 Acc., -1.65 Macro, +0.08 Ev.-F1, 0 FEVER pp |
| RQ2-E5 | Union candidate Oracle | 80 P-contexts | 88.75% | 82.02% | 35.66% | 76.95% | 44.43% | 55.00% | Oracle only; +0.2089 mean-task-value units over Same P |
| RQ2-E6 | Selector failure attribution | 149 valid candidates | -- | -- | -- | -- | -- | -- | Candidate/Judge diagnostic only |
| RQ2-E7 | Two-stage selector | 116 P-contexts | 80.17% | 68.15% | 34.47% | 74.84% | 42.45% | 49.14% | vs Same P: +0.86 Acc., +2.49 Macro, -0.27 Ev.-F1, +0.86 FEVER pp; gain CI crosses zero |
| RQ3-E1 | Same-P test control | 200 claims | 81.00% | 68.66% | 32.44% | 86.52% | 43.39% | 68.00% | Exact control for the following row |
| RQ3-E1 | Controlled evidence correction | 200 claims | 81.00% | 68.66% | 32.68% | 87.21% | 44.23% | 68.00% | vs Same P: +0.84 Ev.-F1 pp, 95% CI [+0.23,+1.46], p=0.0052 |
| RQ3-E1 | Historical A3 shown only as context | 200 claims | 82.50% | 68.63% | 39.54% | 75.88% | 48.45% | 54.50% | RQ3-E1 minus historical A3: -1.50 Acc., +0.03 Macro, -4.21 Ev.-F1, +13.50 FEVER pp; **not a causal comparison** |
| RQ3-E2 | Same-P control | 58 claims | 81.03% | 66.89% | 38.54% | 76.72% | 46.10% | 51.72% | Exact control for the following row |
| RQ3-E2 | Full contextual Dynamic PAJ | 58 claims | 79.31% | 65.65% | 38.47% | 77.29% | 46.04% | 50.00% | Formal matched A3: +1.72 Acc., +4.34 Macro, -0.59 Ev.-F1, 0 FEVER pp; all 95% CIs cross zero |
| RQ3-E2 | Best Fixed | 58 claims | 79.31% | 65.65% | 41.10% | 71.66% | 47.13% | 46.55% | Dynamic has lower Ev.-F1 and joint utility than Fixed |
| RQ3-E2 | Matched A3 | 58 claims | 77.59% | 61.32% | 37.60% | 76.20% | 46.64% | 50.00% | Exact shared-P matched baseline |
| RQ3-E3 | Two-stage selective deployment | 116 P-contexts | 80.17% | 68.15% | 34.47% | 74.84% | 42.45% | 49.14% | Same experiment as RQ2-E7; no exact matched A3 |
| RQ3-E3 | Post-J Oracle | 116 P-contexts | 81.90% | 70.60% | 33.75% | 76.04% | 42.52% | 53.45% | Oracle only; mean gain +0.0613 |
| RQ3-E3 | Direct candidate Oracle | 116 P-contexts | 86.21% | 75.24% | 34.62% | 78.99% | 44.10% | 58.62% | Oracle only; mean gain +0.1469 |

## Diagnostic table for experiments without one complete task row

| ID | Main diagnostic results | What it demonstrates |
|---|---|---|
| RQ1-E1 | P wrong on 34/200; A rescues 8; A damages 14 of 166 correct P outputs; joint-error ratio 3.82x | A has sparse complementary information, but unconditional challenges have negative net effect |
| RQ1-E2 | Oracle chooses REMOVE 41, ADD 15, ACCEPT 2 under the Evidence-F1 objective | The action space contains substantial correction opportunity |
| RQ1-E3 | Frozen policy chooses REMOVE 17, ADD 7, ACCEPT 34 | Gold-free selection captures only a small fraction of the Oracle gap |
| RQ1-E4 | Different label 35.63%; different evidence 89.38%; different proposal 52.50%; union Oracle gain 0.1833; unique value in 10 contexts | A different model increases diversity and the candidate upper bound |
| RQ2-E1 | Dynamic 79.43/64.85 Acc./Macro vs Fixed 81.56/66.38; label Oracle 84.40/70.09 | Strategy opportunity exists, but the learned selector does not identify it reliably |
| RQ2-E2 | 1 deployed switch; sequential-cell accuracy 17.24%; joint Oracle gain 0.1501; captured fraction 0.0006 | Correcting the order of play does not solve weak best-response prediction |
| RQ2-E3 | 20 switches: 14 positive, 6 harmful; positive precision 70%; mean joint gain -0.0153 | More activity does not ensure positive value because harmful losses are larger |
| RQ2-E4 | 53/58 challenge candidates, but only 4 A overrides; 2 useful and 2 harmful; override precision 50% | The bond changes behaviour but does not provide factual information to arbitrate challenges |
| RQ2-E5 | Selector makes 2 switches: 0 beneficial, 1 harmful; mean gain -0.0122 | Heterogeneity alone does not give a gold-free rule for choosing the right A |
| RQ2-E6 | Judge benefit AUC 0.608; harm-avoidance AUC 0.641; accepts 14 beneficial, 22 harmful, 6 unchanged; opportunity recall 0/32 | Weak opportunity detection and arbitration are the main deployment bottlenecks |
| RQ2-E7 | Opportunity AUC 0.562 train OOF and 0.534 validation; two-stage gain +0.0136, 95% CI [-0.0007,+0.0414] | Separating opportunity detection from candidate choice helps the point estimate, but not reliably |
| RQ3-E1 | REMOVE: 82/85 beneficial; ADD: 9/37 beneficial and 27/37 harmful | Narrow REMOVE correction is reliable; ADD is the major source of harm |
| RQ3-E2 | Both P actions and active/Accept A actions are used; 20/20 seeds remain contextual; 0/20 seeds pass readiness | The game is genuinely dynamic, but dynamic behaviour is not equivalent to reliable performance gain |
| RQ3-E3 | 12 active decisions over 116 contexts: 1 beneficial, 2 harmful, 9 unchanged | Selective deployment is the most plausible architecture, but current public features remain too weak |

## Overall comparison with A3

1. **No full dynamic PAJ experiment establishes a statistically reliable
   improvement over matched A3.** RQ3-E2 improves Accuracy and Macro F1 point
   estimates, but loses 0.59 Evidence-F1 points and all paired confidence
   intervals include zero.
2. **RQ3-E1 provides the clearest positive local result:** Evidence F1 increases
   by 0.84 points over the exact Same-P control, with a positive bootstrap
   interval, while label and FEVER outcomes remain unchanged.
3. **Multiple-chain correction raises evidence scores and Oracle opportunity,**
   but does not reverse the main conclusion. Useful corrections exist; the
   system cannot yet identify and arbitrate them reliably without gold.
