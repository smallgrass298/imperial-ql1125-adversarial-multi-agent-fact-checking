# Multi-reference evidence evaluation

## Evaluation rule

During data preparation, every distinct annotated evidence chain for a claim is
retained as an alternative complete reference set. A predicted evidence set is
scored against each reference set and receives its best matching Evidence F1.
FEVER-style joint success requires the correct label and containment of at
least one complete reference set.

The clean data contain 230 training claims, 58 validation claims and 200 test
claims, with 565, 140 and 784 retained reference chains respectively.

## RQ1: correction opportunity and deployed capture

On the clean 58-claim validation split:

| Policy/stage | Accuracy | Macro F1 | Evidence F1 | FEVER joint |
|---|---:|---:|---:|---:|
| Same P reports | 81.03% | 69.07% | 40.35% | 55.17% |
| Evidence-F1 Oracle | 81.03% | 69.07% | 57.69% | 70.69% |
| FEVER Oracle | 81.03% | 69.07% | 57.13% | 75.86% |
| Frozen gold-free policy | 81.03% | 69.07% | 40.56% | 58.62% |

The best atomic action therefore offers a large upper bound, but the frozen
policy captures only +0.21 Evidence-F1 points and +3.45 FEVER-joint points.
The causal diagnosis remains selection/identification rather than absence of
useful edits.

## RQ2: arbitration and selection

- Judge benefit AUC: 0.608.
- Candidates the Judge would accept: 42, comprising 14 beneficial, 22 harmful
  and 6 unchanged candidates; benefit precision is 33.3%.
- Heterogeneous-selector opportunity recall: 0 of 32 opportunities.
- Two-stage validation opportunity AUC: 0.534.
- Frozen two-stage mean gain: +0.0136, with claim-bootstrap 95% CI
  [-0.0007, 0.0414].

The two-stage point estimate is positive, but the interval includes zero and
the readiness criterion remains false.

## RQ3: full contextual PAJ

Results on the 58-claim validation split:

| Policy | Accuracy | Macro F1 | Evidence F1 | FEVER joint |
|---|---:|---:|---:|---:|
| Same-P | 81.03% | 66.89% | 46.10% | 51.72% |
| Full dynamic PAJ | 79.31% | 65.65% | 46.04% | 50.00% |
| Best fixed | 79.31% | 65.65% | 47.13% | 46.55% |
| Matched A3 | 77.59% | 61.32% | 46.64% | 50.00% |

Dynamic minus matched A3 is +1.72 accuracy points, +4.34 Macro-F1 points,
-0.59 Evidence-F1 points and 0 FEVER-joint points. Claim-level bootstrap
intervals all include zero, so the full game does not establish a reliable
advantage over matched A3.

The 200-claim test split contains 200 unique claims and 784 annotated reference
chains. RQ3-E1 obtains a local +0.843 Evidence-F1-point gain over the exact
Same-P control, with no change in label or FEVER outcomes.

## Interpretation

The evaluation shows that useful adversarial corrections exist. The full
mechanism does not identify and arbitrate those corrections reliably from
public features, and it does not significantly outperform matched A3. The
two-stage selector has a positive but uncertain validation estimate.

## Evaluation coverage

The multi-reference protocol is applied to the evidence-dependent RQ1--RQ3
experiments. The early 141-record RQ2 action-table experiment reports its
chain-independent label comparison because a corresponding evidence-level
matrix is not part of the retained experiment outputs.
