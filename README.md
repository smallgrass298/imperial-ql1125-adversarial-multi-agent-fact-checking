# Adversarial Multi-Agent Fact Checking

This repository contains the code and selected machine-readable results used
in the dissertation experiments on dynamic Proposer--Adversary--Judge (PAJ)
mechanisms for evidence-grounded fact checking.

The visible directory structure follows the dissertation rather than the
chronology of software development.

## Repository layout

```text
Baseline_experiments/
  B1_B2_B3_Classifier_Baselines/
  P1_P2_P3_LLM_Prompt_Baselines/

Topology_experiments/
  A_Series_Adversarial_Role_Ablations/
  C_Series_Competitive_Topologies/

Dataset_analysis/              # descriptive statistics used in Chapter 3

GT_experiments/
  RQ1/                         # whether A supplies complementary information
  RQ2/                         # why Dynamic approaches Fixed or ACCEPT
  RQ3/                         # which mechanism is most promising
  _shared_components/
    data_and_metrics/
    protocols_and_prompts/
    candidate_generation/
    contextual_models/
    payoff_and_selection/

results/                       # compact paper-facing tables and summaries
data/README.md                 # expected PolitiHop data layout
tools/                         # reproducibility helper
```

Each RQ directory is divided into the `E1`, `E2`, ... experiment identifiers
used in the dissertation. [`EXPERIMENT_INDEX.md`](EXPERIMENT_INDEX.md)
summarises the question, intervention and output of every experiment.

`GT_experiments/_shared_components` is the common code library used by these
experiments; it is not another group of experiments. Its five functional
categories provide shared data, metrics, protocols, candidate-generation,
contextual-modelling and payoff-selection code. See
[`GT_experiments/_shared_components/README.md`](GT_experiments/_shared_components/README.md).

## Environment

The experiments were run with Python 3.11, PyTorch, Transformers, NumPy,
SciPy, pandas, scikit-learn, joblib, tqdm and Matplotlib. GPU collection used
Llama-3.1-8B-Instruct. The cross-model diagnostic additionally used
Qwen2.5-7B-Instruct. The held-out FEVER evaluation is archived as RQ3-E4.
Model weights and the FEVER and PolitiHop datasets must be obtained separately
under their respective licences.

```bash
python -m pip install -r requirements.txt
```

## Reconstructing the executable package layout

The RQ/E hierarchy is designed for readable archival and review. The original
experiments used cross-package Python imports, so a helper creates a temporary
runtime view without changing the archived source tree:

```bash
bash tools/check_experiment.sh RQ3-E2
```

The helper creates and removes a temporary import-compatible view. The
reader-facing experiment names remain the RQ/E identifiers above. To inspect
or run commands manually, use `tools/create_runtime_view.sh` with an empty
output directory.

## Results

The concise cross-experiment tables are:

- `results/RESULTS_MASTER_TABLE.csv`
- `results/RQ1_RQ3_ALL_METRICS_A3_COMPARISON.csv`
- `results/results_machine_readable.json`

Generated claim-level outputs, scheduler scripts and logs, model caches,
exploratory versions not cited by the dissertation, meeting material and
dissertation build files are excluded.
