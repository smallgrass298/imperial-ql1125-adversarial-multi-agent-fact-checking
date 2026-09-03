from dataclasses import dataclass
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v7" / "rollouts"
TEST_TSV = ROOT / "data" / "politihop_test.tsv"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

P_ACTIONS = ("P-DECOMPOSE", "P-CHAIN")
A_ACTIONS = ("A-FALSIFY", "A-BOUNDARY")
CELL_ACTIONS = tuple(f"{p}|{a}" for p in P_ACTIONS for a in A_ACTIONS)
ALPHAS = (10.0, 30.0, 100.0, 300.0)
FOLDS = 5
QRE_TEMPERATURE = 0.20
QRE_STEPS = 80

MAX_ACCURACY_LOSS = 0.005
MAX_MACRO_F1_LOSS = 0.005
MAX_EVIDENCE_F1_LOSS = 0.005
MAX_FEVER_LOSS = 0.005
MIN_ACTION_SHARE = 0.05
MAX_MEAN_REGRET = 0.20


@dataclass(frozen=True)
class Budgets:
    scout: int = 180
    adversary: int = 340
    rebuttal: int = 260
    judge: int = 360


@dataclass(frozen=True)
class PayoffWeights:
    p_label_correct: float = 0.90
    p_evidence_precision: float = 0.20
    p_evidence_recall: float = 0.40
    p_fever: float = 0.55
    p_cost: float = 0.04

    a_valid_correction: float = 1.50
    a_correct_independent_agreement: float = 0.30
    a_baseless_disagreement: float = 1.40
    a_missed_p_error: float = 0.80
    a_evidence_precision: float = 0.15
    a_evidence_recall: float = 0.25
    a_cost: float = 0.05

    shared_label_correct: float = 1.00
    shared_evidence_precision: float = 0.15
    shared_evidence_recall: float = 0.40
    shared_fever: float = 0.70
    shared_cost: float = 0.04


BUDGETS = Budgets()
PAYOFFS = PayoffWeights()
