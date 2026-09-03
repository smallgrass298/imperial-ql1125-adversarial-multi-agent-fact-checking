# Final multiple-evidence-chain recalculation

## Evaluation rule

Each claim keeps every distinct annotated evidence chain as an alternative
complete reference set. A predicted evidence set is scored against every
reference chain and receives its best matching Evidence F1. FEVER-style joint
success requires the correct label and containment of at least one complete
reference chain. Sentence indices from different chains are never merged.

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

The two-stage point estimate becomes positive after correct chain scoring, but
the interval includes zero and the readiness criterion remains false.

## RQ3: full contextual PAJ

Corrected 58-claim validation metrics:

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

The 200-claim test split has no duplicate-claim rows. Its A3 and controlled
V8.8 evidence scores therefore do not change under this repair. V8.8 retains
its local +0.843 Evidence-F1-point gain over the exact Same-P control, with no
change in label or FEVER outcomes.

## Effect on the dissertation conclusion

The absolute evidence scores and Oracle gaps change materially, but the main
causal conclusion does not reverse. Useful adversarial corrections exist;
correct multiple-chain evaluation reveals more of them. The full mechanism
still fails to identify and arbitrate those corrections reliably without gold,
and it does not significantly outperform matched A3. The most important
interpretive change is that the two-stage selector now has a positive but
uncertain validation estimate rather than exactly zero gain.

## Recalculation scope

V8.5, V13 and V15 were rematerialised with all alternative reference chains
and their available selection analyses were rerun. V15.1--V15.3 were also
rerun from the corrected matrices. V11.5 and V11.8 were rescored on their
frozen selected outputs because their upstream routing matrices were not
available locally. The early 141-record RQ2 action-table experiment retains
only its chain-independent label comparison in the paper.
