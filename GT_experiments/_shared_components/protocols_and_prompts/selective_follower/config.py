"""Frozen paths and train-only selection thresholds for V11.6.3."""

from pathlib import Path

from game_theory_experiments_v11_independent_debate.config import (
    A_ACTIONS,
    CELL_ACTIONS,
    P_ACTIONS,
)


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_6_2_derived_response"
TRAIN_RAW = SOURCE / "rollouts" / "train_game.jsonl"
VALID_RAW = SOURCE / "rollouts" / "valid_game.jsonl"
ARTIFACT_DIR = PACKAGE / "artifacts"
ROLLOUT_DIR = PACKAGE / "rollouts"
LOG_DIR = PACKAGE / "logs"

OLD_EMBEDDINGS = (
    ROOT / "game_theory_experiments_v11_6_conditional_adversary"
    / "artifacts" / "claim_pool_p_report_embeddings.pkl"
)
NEW_EMBEDDINGS = SOURCE / "artifacts" / "claim_pool_p_report_embeddings.pkl"

FOLDS = 5
ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0)
CORRECTION_MARGINS = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.0e9)
ROUTER_MARGINS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 1.0e9)

MIN_GATE_TRAIN_ACCEPTED = 8
MIN_GATE_TRAIN_PRECISION = 0.80
MIN_GATE_VALID_USEFUL = 3
MIN_GATE_VALID_PRECISION = 0.70
MIN_ROUTER_SWITCH_SHARE = 0.05
MIN_ROUTER_SWITCH_PRECISION = 0.60
MAX_TASK_LOSS = 0.005

__all__ = (
    "A_ACTIONS", "ALPHAS", "ARTIFACT_DIR", "CELL_ACTIONS",
    "CORRECTION_MARGINS", "FOLDS", "LOG_DIR", "MAX_TASK_LOSS",
    "MIN_GATE_TRAIN_ACCEPTED", "MIN_GATE_TRAIN_PRECISION",
    "MIN_GATE_VALID_PRECISION", "MIN_GATE_VALID_USEFUL",
    "MIN_ROUTER_SWITCH_PRECISION", "MIN_ROUTER_SWITCH_SHARE",
    "NEW_EMBEDDINGS", "OLD_EMBEDDINGS", "P_ACTIONS", "PACKAGE",
    "ROLLOUT_DIR", "ROOT", "ROUTER_MARGINS", "SOURCE", "TRAIN_RAW",
    "VALID_RAW",
)
