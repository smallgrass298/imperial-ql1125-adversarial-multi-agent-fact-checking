# RQ3 Results: Which Mechanism Is Most Promising?

## RQ3-E1 — Controlled Evidence Correction

This experiment evaluates the constrained evidence game on 200 claims.

P is fixed; A chooses ADD, REMOVE or ACCEPT; A cannot change P's label.

| Metric | Same-P | Controlled game | Difference |
|---|---:|---:|---:|
| Accuracy | 81.00% | 81.00% | 0.00 pp |
| Macro F1 | 68.66% | 68.66% | 0.00 pp |
| Evidence F1 | 43.39% | approximately 44.23% | +0.843 pp |
| FEVER joint | 68.00% | 68.00% | 0.00 pp |

- Evidence-F1 paired 95% CI: `[0.233, 1.459]` pp; `p=0.0052`.
- REMOVE: 85 actions, 82 beneficial and 3 harmful.
- ADD: 37 actions, 9 beneficial, 27 harmful and 1 unchanged.

**Boundary:** this is the strongest local causal result, not a full PAJ improvement.

## RQ3-E2 — Full Contextual Dynamic PAJ

This experiment uses the clean 230/58/200 split and reports paired results on 58 validation claims.

Game form:

`Nature → P action → P report → A action → one J comparison → final P/A choice`

- P actions: DIRECT and DECOMPOSE.
- A actions: ACCEPT, LABEL-CHALLENGE and EVIDENCE-CHALLENGE.
- Complete `2×3` train/validation counterfactual matrix.
- P and A use gold-free ridge value models and grouped-OOF frozen margins.
- J score: `0.35D + 0.25C + 0.20E + 0.20K - 0.25H`.

Paired validation differences:

| Control | Δ Accuracy | Δ Macro F1 | Δ Evidence F1 | Δ FEVER joint |
|---|---:|---:|---:|---:|
| Same-P | -1.72 pp `[-5.17,0.00]` | -1.23 pp `[-4.13,0.00]` | -0.06 pp `[-0.18,0.00]` | -1.72 pp `[-5.17,0.00]` |
| Best fixed | 0.00 pp `[-5.17,5.17]` | 0.00 pp `[-3.39,3.43]` | -1.09 pp `[-4.02,1.81]` | +3.45 pp `[-5.17,12.07]` |
| Exact matched A3 | +1.72 pp `[-5.17,10.34]` | +4.34 pp `[-6.83,15.64]` | -0.59 pp `[-3.54,2.37]` | 0.00 pp `[-8.62,8.62]` |

Robustness:

- 20/20 predeclared grouped-OOF seeds deploy multiple contextual actions.
- 0/20 are all-ACCEPT.
- 0/20 pass the complete validation readiness gate.

**Inference:** this is a genuine contextual sequential game, but dynamic behaviour does not yield a reliable task improvement over matched A3.

### Offline one-factor sensitivity

The multi-reference evaluation matrices were reused without new LLM calls. Every
setting repeats grouped five-fold train OOF selection before frozen validation.

| Factor | Values | Active-rate range | Beneficial/harmful overrides | Accuracy range | Evidence F1 range | Ready |
|---|---|---:|---:|---:|---:|---:|
| Judge margin | 0, .10, .25, .40, .60 | 15.52--27.59% | 0--1 / 0--3 | 77.59--81.03% | 45.20--46.04% | 0/5 |
| Harm penalty | 0, .40, .80, 1.20, 1.60 | 13.79--25.86% | 0 / 1--2 | 77.59--79.31% | 45.09--46.04% | 0/5 |
| Maximum task loss | 0, .005, .01, .02 | 20.69% | 0 / 1 | 79.31% | 46.04% | 0/4 |
| Override precision | .50, .65, .75, .85 | 20.69% | 0 / 1 | 79.31% | 46.04% | 0/4 |

No setting passed the complete validation readiness criteria.  The result
shows that the main conclusion is not driven by one isolated coefficient.

## RQ3-E3 — Two-Stage Selective Deployment

This experiment evaluates the two-stage selector on 58 validation claims and 116 P-contexts.

| Validation policy | Accuracy | Macro F1 | Evidence F1 | FEVER | Mean gain | Active |
|---|---:|---:|---:|---:|---:|---:|
| Same-P | 79.31% | 65.65% | 42.72% | 48.28% | 0.0000 | 0 |
| One-stage selector | 80.17% | 68.15% | 41.90% | 50.00% | 0.0174 | 31 |
| Two-stage selector | 80.17% | 68.15% | 42.45% | 49.14% | 0.0136 | 12 |
| Post-J Oracle | 81.90% | 70.60% | 42.52% | 53.45% | 0.0613 | 10 |
| Direct-candidate Oracle | 86.21% | 75.24% | 44.10% | 58.62% | 0.1469 | 31 |

The opportunity detector reaches validation diagnostic AUC `0.534`, but the frozen policy cannot identify enough useful contexts. RQ3-E3 supports a selective architecture in principle; it does not establish deployable improvement.

## RQ3 conclusion

The most promising direction is selective, action-specific correction. Evidence REMOVE has a favourable local risk profile. ADD and label challenge require separate, stronger gates. The full PAJ mechanism supplies the main methodological contribution and genuine dynamic-game evidence, while the two-stage decomposition is the best-supported future architecture. No current result justifies claiming statistically reliable superiority over matched A3.
