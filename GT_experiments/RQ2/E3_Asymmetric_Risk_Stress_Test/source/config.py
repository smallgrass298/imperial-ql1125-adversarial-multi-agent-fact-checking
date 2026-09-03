"""Frozen V11.8 paths and train-only policy grids."""

from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_7_typed_adversary"
TRAIN_RAW = SOURCE / "rollouts/train_game.jsonl"
VALID_RAW = SOURCE / "rollouts/valid_game.jsonl"
ARTIFACT_DIR = PACKAGE / "artifacts"
ROLLOUT_DIR = PACKAGE / "rollouts"
LOG_DIR = PACKAGE / "logs"

OLD_EMBEDDINGS = (
    ROOT / "game_theory_experiments_v11_6_conditional_adversary"
    / "artifacts/claim_pool_p_report_embeddings.pkl"
)
NEW_EMBEDDINGS = (
    ROOT / "game_theory_experiments_v11_6_2_derived_response"
    / "artifacts/claim_pool_p_report_embeddings.pkl"
)

P_ACTIONS = ("P-DECOMPOSE", "P-CHAIN")
A_ACTIONS = ("A-BOUNDARY", "A-FALSIFY")
FOLDS = 5
ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0)

# The Gate uses one partially pooled model because only six train Boundary
# corrections exist. It still selects a separate margin for each audit type.
GATE_MARGINS = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.0e9)
GATE_RISK_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0)
MIN_GATE_TRAIN_ACCEPTED = 6
MIN_GATE_TRAIN_PRECISION = 0.70
MIN_GATE_VALID_USEFUL = 2
MIN_GATE_VALID_PRECISION = 0.67

ROUTER_MARGINS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 1.0e9)
POSITIVE_BONUSES = (0.0, 0.25, 0.50)
HARM_MULTIPLIERS = (1.0, 2.0, 3.0)
MIN_SWITCH_SHARE = 0.05
MIN_TRAIN_SWITCH_PRECISION = 0.62
MIN_VALID_SWITCH_PRECISION = 0.60
MAX_TASK_LOSS = 0.005

