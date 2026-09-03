# RQ1 Results: Does A Add Complementary Information?

## RQ1-E1 — Item-Level Adversary Audit

This analysis uses the saved 200-claim A3 records.

| Condition | A correct | A wrong | Total |
|---|---:|---:|---:|
| P correct | 152 | 14 | 166 |
| P wrong | 8 | 26 | 34 |
| Total | 160 | 40 | 200 |

Additional results:

- A covers 8 of 34 P errors (`23.5%`).
- A damages 14 of 166 correct P decisions.
- Unconditionally following A on disagreement gives 8 rescues and 14 losses, net `-6`.
- P and A joint errors are about `3.82×` the independence expectation.
- P-only Macro F1 is `71.07%`; final A3 Macro F1 is `68.63%`.
- Judge retains 2 of the 8 useful A corrections and blocks 11 of the 14 harmful A challenges.

**Inference:** A has real but sparse complementary information. The presence of A is not sufficient; candidate identification and arbitration are separate requirements.

## RQ1-E2 — Clean Atomic Edit Opportunity

This experiment uses 58 clean validation claims.

| Method | Evidence F1 | FEVER joint |
|---|---:|---:|
| P-only | 40.35% | 55.17% |
| Evidence-F1 Oracle | 57.69% | 70.69% |
| Gain | +17.33 pp | +15.52 pp |

The Evidence-F1 Oracle chooses REMOVE for 41 claims, ADD for 15, and ACCEPT for two. A separately optimised FEVER Oracle reaches 75.86% FEVER joint, a gain of 20.69 percentage points over P-only.

**Inference:** useful evidence corrections exist in the permitted action space. The Oracle is a non-deployable editability diagnostic, not achieved performance.

## RQ1-E3 — Frozen Constrained Edit Policy

This experiment uses the same 58 clean validation claims.

| Method | Evidence F1 | FEVER joint |
|---|---:|---:|
| P-only | 40.35% | 55.17% |
| Frozen gold-free policy | 40.56% | 58.62% |
| Gain | +0.21 pp | +3.45 pp |

The deployed policy chooses REMOVE for 17 claims, ADD for seven, and ACCEPT for 34.

**Inference:** the action space is useful, but public features identify REMOVE opportunities much more reliably than ADD opportunities. Most of the Oracle opportunity is therefore lost during gold-free ranking and selection.

## RQ1-E4 — Cross-Model Candidate Diversity

This diagnostic uses 40 claims and 80 P-contexts; P and J are fixed to Llama, while A changes from Llama to Qwen.

| Diagnostic | Result |
|---|---:|
| Different direct label rate | 35.63% |
| Different evidence rate | 89.38% |
| Different proposal-decision rate | 52.50% |
| Llama-A candidate Oracle gain | 0.1421 |
| Qwen-A candidate Oracle gain | 0.0896 |
| Union candidate Oracle gain | 0.1833 |
| Union gain over Llama-only Oracle | 0.0411 |
| Contexts with unique different-model value | 10 |

**Inference:** model heterogeneity creates genuine candidate diversity and a higher opportunity upper bound. Because selection uses gold in this audit, it does not establish deployable improvement.

## RQ1 conclusion

A is neither redundant nor reliably beneficial. It sometimes corrects P and heterogeneous/shortlist designs increase useful candidate coverage, but good interventions are sparse and coexist with substantial downside. This motivates RQ2: why public, gold-free selection signals fail to convert the available opportunity into safe dynamic gain.
