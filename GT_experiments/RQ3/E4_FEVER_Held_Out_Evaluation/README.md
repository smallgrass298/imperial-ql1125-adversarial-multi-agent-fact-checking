# RQ3-E4: Held-out evaluation on FEVER

This directory contains the FEVER experiment reported as RQ3-E4 in the
dissertation. It trains the contextual Proposer--Adversary--Judge selector on a
FEVER training sample, freezes the selected policy after validation, and
evaluates it once on a held-out FEVER paper-test sample.

## Experimental design

- Training: 120 balanced `SUPPORTS`/`REFUTES` claims used for grouped
  out-of-fold policy learning and final fitting.
- Validation: 60 balanced claims used once to select and freeze the policy.
- Test: 100 balanced claims held out until the policy is frozen.
- Evidence pool: every annotated evidence sentence plus deterministic
  same-page distractors from the official June 2017 Wikipedia snapshot.
- Model: Llama-3.1-8B-Instruct in FP16 with greedy decoding.
- Proposer actions: `P-DIRECT` and `P-DECOMPOSE`.
- Adversary actions: `A-ACCEPT`, `A-LABEL-CHALLENGE`, and
  `A-EVIDENCE-CHALLENGE`.
- Judge: anonymous pairwise comparison using the same linear scoring rule as
  the PolitiHop mechanism.

`NOT ENOUGH INFO` is excluded because it has no annotated evidence set for
Evidence F1 and is not equivalent to PolitiHop's `Half-True` label. RQ3-E4 is
therefore a binary, evidence-grounded verification experiment.

## Released files

- `source/`: data preparation, generation, policy fitting, evaluation, and
  reporting code;
- `tests/`: CPU-only tests for the metrics, protocol, data conversion, and
  selector;
- `data/README.md`: instructions for obtaining the official FEVER files.

Generated claims, the Wikipedia snapshot, model caches, rollouts, fitted
artifacts, logs, and site-specific scheduler scripts are not committed. The
reported aggregate metrics are retained in the repository-level `results/`
directory.

## Reproducibility check

From the repository root, create the temporary package layout and run the
archived CPU tests with:

```bash
bash tools/check_experiment.sh RQ3-E4
```

The source package is exposed as `FEVER_in_domain_framework` inside that
temporary runtime view because this was its package name when the experiment
was executed.

## Data sources

- FEVER dataset: <https://fever.ai/dataset/fever.html>
- Thorne et al. (2018): <https://aclanthology.org/N18-1074/>
