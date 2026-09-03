# Baseline Experiments

The baseline names follow Chapter 3 of the dissertation.

## B1--B3 classifier baselines

- **B1:** non-text Random Forest.
- **B2:** BERT with claim and evidence text.
- **B3:** BERT representations fused with non-text features.

`B1_B2_B3_Classifier_Baselines/train_and_compare_b1_b2_b3.py` is the
controlled implementation of all three systems. The other two scripts run the
reported multi-seed robustness check and B2/B3 error analysis.

## P1--P3 prompt baselines

`P1_P2_P3_LLM_Prompt_Baselines` contains the zero-shot, few-shot and revised
P3 prompt evaluations used in the preliminary comparison.

The A-series and C-series multi-agent systems are topology experiments, so
they are stored separately under `Topology_experiments`.
