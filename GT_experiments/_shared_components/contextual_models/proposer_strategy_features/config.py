"""Frozen settings for the V9 P-strategy feasibility audit."""

from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v7" / "rollouts"
TEST_TSV = ROOT / "data" / "politihop_test.tsv"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

P_ACTIONS = ("P-DECOMPOSE", "P-CHAIN", "P-FALSIFY")
ALPHAS = (3.0, 10.0, 30.0, 100.0, 300.0)
FOLDS = 5

# A payoff is always coefficient x measured feature.  The reference profile is
# used for model fitting.  The other profiles are diagnosis-only checks: a P
# pair is not considered robust if its apparent complementarity exists under
# only one convenient set of weights.
PAYOFF_PROFILES = {
    "reference": {
        "label_correct": 1.00,
        "evidence_precision": 0.25,
        "evidence_recall": 0.45,
        "fever_joint": 0.75,
        "invalid_citation_rate": -0.75,
    },
    "balanced_evidence": {
        "label_correct": 1.00,
        "evidence_precision": 0.35,
        "evidence_recall": 0.35,
        "fever_joint": 0.75,
        "invalid_citation_rate": -0.75,
    },
    "precision_leaning": {
        "label_correct": 1.00,
        "evidence_precision": 0.55,
        "evidence_recall": 0.20,
        "fever_joint": 0.75,
        "invalid_citation_rate": -0.75,
    },
    "recall_leaning": {
        "label_correct": 1.00,
        "evidence_precision": 0.20,
        "evidence_recall": 0.55,
        "fever_joint": 0.75,
        "invalid_citation_rate": -0.75,
    },
}

# These gates are frozen before this audit is run on HPC.
MIN_PAIR_ORACLE_UTILITY_GAIN = 0.02
MIN_ACTION_SHARE = 0.05
MAX_OOF_ACCURACY_LOSS = 0.005
MAX_OOF_EVIDENCE_F1_LOSS = 0.005
MAX_OOF_FEVER_LOSS = 0.005
MAX_VALID_ACCURACY_LOSS = 0.005
MAX_VALID_EVIDENCE_F1_LOSS = 0.005
MAX_VALID_FEVER_LOSS = 0.005
