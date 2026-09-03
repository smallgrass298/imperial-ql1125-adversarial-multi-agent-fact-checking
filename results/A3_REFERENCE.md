# A3 Reference Results

## Authoritative saved run

- Source: saved A3 200-claim evaluation; compact values retained in this file.
- Model: `meta-llama/Llama-3.1-8B-Instruct`
- Split: 200-claim test split
- Calls per claim: P, A and J (`3.0` calls)

## Task metrics

| Metric | Value |
|---|---:|
| Accuracy | 82.50% |
| Macro F1 | 68.6338% |
| Micro F1 | 82.50% |
| Weighted F1 | 83.0943% |
| Cohen's kappa | 0.5847 |
| Evidence precision | 39.5441% |
| Evidence recall | 75.8837% |
| Evidence F1 | 48.4471% |
| FEVER-style joint | 54.50% |
| Mean prompt tokens/claim | 3030.71 |
| Mean generated tokens/claim | 345.155 |
| Mean latency/claim | 8.8495 s |

## Role metrics

| Role | Accuracy | Macro F1 | Evidence F1 |
|---|---:|---:|---:|
| Proposer | 83.00% | 71.0662% | 51.6132% |
| Adversary | 80.00% | 55.9648% | 47.6861% |
| Judge/final | 82.50% | 68.6338% | 48.4471% |

## Behaviour counts

- P wrong: 34; P correct: 166.
- P/A agree: 175; disagree/challenge: 25.
- A supplies the correct label on 8 of 34 P errors (`23.53%`).
- A is wrong on 14 of 166 correct P reports.
- Challenge precision: `32%`.
- Judge flips: 7, of which 3 are beneficial and 4 harmful.
- P/A joint errors: 26; the observed joint error is about `3.82×` the independence expectation.

## Comparison warning

These absolute A3 numbers may be compared directly only with systems evaluated on the same claim set and with compatible P/evidence preprocessing. Same-P is the correct causal control for the incremental A/J stage. A separately regenerated system needs an exact matched-A3 run for a strict paired comparison.
