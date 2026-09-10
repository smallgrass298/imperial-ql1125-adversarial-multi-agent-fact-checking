# Dissertation Experiment Index

## Baseline experiments

| ID | Directory | Role in the dissertation |
|---|---|---|
| B1 | `Baseline_experiments/B1_B2_B3_Classifier_Baselines` | Non-text Random Forest. |
| B2 | `Baseline_experiments/B1_B2_B3_Classifier_Baselines` | BERT with claim and evidence text. |
| B3 | `Baseline_experiments/B1_B2_B3_Classifier_Baselines` | BERT representations fused with non-text features. |
| P1--P3 | `Baseline_experiments/P1_P2_P3_LLM_Prompt_Baselines` | Single-LLM prompt baselines and protocol variants. |

## Multi-agent topology experiments

| Series | Directory | Role in the dissertation |
|---|---|---|
| A series | `Topology_experiments/A_Series_Adversarial_Role_Ablations` | S0 and A2/A3/A4 role ablations; A3 is the Proposer--Adversary--Judge reference. |
| C series | `Topology_experiments/C_Series_Competitive_Topologies` | Competitive two-, three- and four-role topology controls. |

## RQ1: Does the Adversary add complementary information?

| ID | Directory | Purpose |
|---|---|---|
| RQ1-E1 | `GT_experiments/RQ1/E1_Item_Level_Adversary_Audit` | Counts P errors, A rescues and A-induced damage in the saved A3 interaction. |
| RQ1-E2 | `GT_experiments/RQ1/E2_Causal_Opportunity_Funnel` | Separates action-space opportunity, A generation, Judge retention and final selection. |
| RQ1-E3 | `GT_experiments/RQ1/E3_Shortlist_Candidate_Generation` | Tests whether ranked ADD/REMOVE shortlists improve candidate generation. |
| RQ1-E4 | `GT_experiments/RQ1/E4_Cross_Model_Candidate_Diversity` | Holds P and J fixed while changing the model used by A. |

## RQ2: Why does Dynamic approach Fixed or ACCEPT?

| ID | Directory | Purpose |
|---|---|---|
| RQ2-E1 | `GT_experiments/RQ2/E1_Early_Dynamic_Versus_Fixed` | Compares contextual strategy selection with fixed strategy cells. |
| RQ2-E2 | `GT_experiments/RQ2/E2_Sequential_Report_Conditioned_Selector` | Lets A condition its choice on P's realised public report. |
| RQ2-E3 | `GT_experiments/RQ2/E3_Asymmetric_Risk_Stress_Test` | Tests positive-switch bonuses against harmful-switch risk. |
| RQ2-E4 | `GT_experiments/RQ2/E4_Public_Confidence_Bond_Game` | Tests whether public P commitment produces useful selective challenge. |
| RQ2-E5 | `GT_experiments/RQ2/E5_Gold_Free_Heterogeneous_Selector` | Selects between P and candidates from two A models using public features. |
| RQ2-E6 | `GT_experiments/RQ2/E6_Selector_Failure_Attribution` | Attributes failure to candidate quality, Judge discrimination or opportunity detection. |
| RQ2-E7 | `GT_experiments/RQ2/E7_Two_Stage_Opportunity_Selector` | Separates whether to challenge from which candidate to choose. |

## RQ3: Which mechanism is most promising?

| ID | Directory | Purpose |
|---|---|---|
| RQ3-E1 | `GT_experiments/RQ3/E1_Controlled_Evidence_Correction` | Restricts intervention to evidence ADD, REMOVE or ACCEPT and evaluates the paired effect. |
| RQ3-E2 | `GT_experiments/RQ3/E2_Final_Contextual_Dynamic_PAJ` | Implements the complete two-P-action, three-A-action sequential game and its final statistical audit. |
| RQ3-E3 | `GT_experiments/RQ3/E3_Two_Stage_Selective_Deployment` | Separates opportunity detection from candidate selection. |
| RQ3-E4 | `GT_experiments/RQ3/E4_FEVER_Held_Out_Evaluation` | Fits the selector on FEVER training data and evaluates the frozen policy on a held-out FEVER test sample. |
