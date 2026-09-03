"""Frozen paths and safety thresholds for V11.6.1."""

from pathlib import Path

from game_theory_experiments_v11_independent_debate.config import ALPHAS, FOLDS


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_6_conditional_adversary"
SOURCE_ROLLOUT_DIR = SOURCE / "rollouts"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
ROUTER_ARTIFACT_DIR = ARTIFACT_DIR / "router"
LOG_DIR = PACKAGE / "logs"

PROTOCOL_INVALID_PENALTY = 1.0
GATE_MARGINS = (0.0, 0.05, 0.10, 0.20, 0.40, 0.80, 1.0e9)
MIN_TRAIN_USEFUL_ACCEPTS = 3
MIN_CORRECTION_PRECISION = 0.70

__all__ = (
    "ALPHAS", "ARTIFACT_DIR", "FOLDS", "GATE_MARGINS", "LOG_DIR",
    "MIN_CORRECTION_PRECISION", "MIN_TRAIN_USEFUL_ACCEPTS", "PACKAGE",
    "PROTOCOL_INVALID_PENALTY", "ROLLOUT_DIR", "ROOT",
    "ROUTER_ARTIFACT_DIR", "SOURCE", "SOURCE_ROLLOUT_DIR",
)

