# RQ2 Results: Why Does Dynamic Play Approach Fixed or Accept?

## RQ2-E1 — Early Dynamic versus Fixed

This experiment evaluates a full 4×4 strategy matrix on 141 validation claims.

| Policy | Accuracy | Macro F1 | Evidence F1 | FEVER joint |
|---|---:|---:|---:|---:|
| Learned dynamic | 79.43% | 64.85% | 28.07% | 21.28% |
| Best fixed cell | 81.56% | 66.38% | 25.48% | 18.44% |
| Oracle | 84.40% | 70.09% | 35.55% | 26.95% |

- The saved best dynamic policy uses all four P and all four A strategies.
- The restricted aggregate pure best-response cell is `P-CHAIN × A-INDEPENDENT`.
- The gap between Oracle and learned policy demonstrates opportunity without identifiability.

## RQ2-E2 — Sequential Report-Conditioned Selector

This experiment uses 58 validation claims.

- A sees the realised P report before selecting its action.
- Only 1 deployed strategy switch occurs.
- Sequential cell prediction accuracy: `17.24%`.
- Mean joint Oracle gain over fixed: approximately `0.1501`.
- Fraction of Oracle gain captured: approximately `0.0006`.
- `both_players_are_dynamic=false`; no test authorisation.

**Inference:** correcting the order of play does not solve the weak predictability of claim-specific best responses.

## RQ2-E3 — Asymmetric-Risk Stress Test

This experiment uses 58 validation claims.

- Selected configuration: positive switch bonus `0.5`, harm multiplier `1.0`, margin `0.01`.
- 20 validation A switches: 14 positive and 6 harmful.
- Positive-switch precision: `70%`.
- Mean realised joint gain: approximately `-0.0153`.
- P remains non-dynamic and readiness is false.

**Inference:** increasing the reward for positive switches increases activity, but rare large losses dominate the mean. Incentive changes do not create information about candidate correctness.

## RQ2-E4 — Public Confidence-Bond Game

This experiment compares the base bond, score-gated and typed-action mechanisms on 58 validation claims.

P publishes HIGH/LOW commitment before A acts. The bond changes incentives but is hidden from J.

| Variant | Active behaviour | Δ Accuracy vs matched A3 | Δ Macro F1 | Δ Evidence F1 | Δ FEVER |
|---|---|---:|---:|---:|---:|
| Public confidence-bond game | 57/58 ACCEPT | +1.72 pp | +5.43 pp | +0.26 pp | -5.17 pp |

Neither variant passes readiness.

**Inference:** the bond is a real sequential strategic action, but changes risk appetite rather than factual information. Under sparse opportunity and weak arbitration, the safe empirical response is near-ACCEPT.

## RQ2-E5 — Gold-Free Heterogeneous Selector

This experiment uses 40 claims and 80 P-contexts.

- 2 switches: no beneficial switch and one harmful switch.
- Mean gain: `-0.01217`.
- Claim-bootstrap 95% CI: `[-0.0365, 0]`.
- Both A models are selected, but accuracy/harm/gain readiness checks fail.

**Inference:** heterogeneity expands candidates but the selector cannot reliably identify the useful model/action without gold.

## RQ2-E6 — Selector Failure Attribution

This experiment analyses the candidate and selector outputs from RQ2-E5.

Candidate quality:

| Candidate type | Valid | Beneficial | Harmful | Mean gain |
|---|---:|---:|---:|---:|
| Llama evidence challenge | 50 | 12 | 31 | -0.03877 |
| Llama label challenge | 63 | 6 | 55 | -0.89738 |
| Qwen evidence challenge | 44 | 9 | 15 | -0.06163 |
| Qwen label challenge | 15 | 6 | 9 | -0.18943 |

Judge/selector diagnostics:

- benefit AUC from Judge score gap: `0.608`;
- harm-avoidance AUC: `0.641`;
- J would accept 42 candidates: 14 beneficial, 22 harmful, 6 unchanged;
- accepted benefit precision: `33.3%`;
- opportunity detection recall: `0/32`.

**Inference:** the bottleneck is identifiable: rare opportunity, risky candidates and weak public score discrimination—not merely Router implementation.

## RQ2-E7 — Two-Stage Opportunity Selector

This experiment uses the complete train and validation strategy matrices.

| Quantity | Train grouped OOF | Validation post-hoc diagnostic |
|---|---:|---:|
| Contexts | 460 | 116 |
| Opportunity contexts | 34 | 10 |
| Opportunity prevalence | 7.39% | 8.62% |
| Opportunity AUC | 0.562 | 0.534 |

Frozen configuration: opportunity threshold `0.35`, benefit margin `0.1`, harm limit `0.2`.

- Frozen two-stage validation policy makes 12 active decisions.
- Validation mean gain is `+0.0136`; its claim-bootstrap 95% CI is `[-0.0007, 0.0414]`.
- Direct candidate Oracle mean gain is `0.1469`.
- No test policy is authorised.

## RQ2 conclusion

Dynamic collapse is substantive. Useful interventions are rare, P/A errors are correlated, Judge discrimination is weak, and downside is asymmetric. Because selectors cannot identify the few beneficial deviations from public variables, safety gates rationally favour Accept or a fixed cell. A pure restricted response remains a valid game-theoretic outcome, but it is not evidence of successful contextual adaptation.
