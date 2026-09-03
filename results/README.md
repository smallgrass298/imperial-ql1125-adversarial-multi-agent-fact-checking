# Curated Paper Results

This directory contains compact, paper-facing summaries rather than generated
model outputs.

- `RESULTS_MASTER_TABLE.csv`: one row per retained experiment.
- `RQ1_RQ3_ALL_METRICS_A3_COMPARISON.csv`: key metrics and A3 comparisons.
- `results_machine_readable.json`: structured version of the principal results.
- `RQ1/RESULTS.md`, `RQ2/RESULTS.md`, `RQ3/RESULTS.md`: interpretation by
  research question.
- `A3_REFERENCE.md`: the authoritative A3 reference values.
- `MULTI_REFERENCE_EVIDENCE_EVALUATION.md`: evaluation protocol and results for
  claims with alternative gold evidence chains.
- `multi_reference_evidence_metrics.json`: detailed machine-readable metrics
  under the same evaluation protocol.

The master table, comparison table and `results_machine_readable.json` use the
multiple-reference evidence evaluation reported in the dissertation.

Claim-level rollouts, model responses, scheduler logs and intermediate
artifacts are generated data and are not part of the source-code release.
