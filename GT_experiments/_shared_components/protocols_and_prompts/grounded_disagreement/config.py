"""Paths and frozen design choices for V11.3."""

from pathlib import Path

from game_theory_experiments_v11_independent_debate.config import (
    A_ACTIONS,
    ALPHAS,
    CELL_ACTIONS,
    FOLDS,
    MAX_ACCURACY_LOSS,
    MAX_EVIDENCE_F1_LOSS,
    MAX_FEVER_LOSS,
    MAX_MACRO_F1_LOSS,
    MAX_MEAN_REGRET,
    MIN_ACTION_SHARE,
    P_ACTIONS,
    QRE_STEPS,
    QRE_TEMPERATURE,
)


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_2_disagreement_arbitration" / "rollouts"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

DEFENSE_MAX_TOKENS = 220
CHALLENGE_MAX_TOKENS = 240
ARBITER_MAX_TOKENS = 240
ARBITER_MIN_CONFIDENCE = 3.0

# The deployment margin is selected on grouped train OOF only from this frozen
# grid. Validation and test never select or tune it.
QRE_GAIN_MARGINS = (0.0, 0.025, 0.05, 0.10, 0.20, 1.0e9)

__all__ = (
    "A_ACTIONS", "ALPHAS", "ARBITER_MAX_TOKENS",
    "ARBITER_MIN_CONFIDENCE", "ARTIFACT_DIR", "CELL_ACTIONS",
    "CHALLENGE_MAX_TOKENS", "DEFENSE_MAX_TOKENS", "FOLDS", "LOG_DIR",
    "MAX_ACCURACY_LOSS", "MAX_EVIDENCE_F1_LOSS", "MAX_FEVER_LOSS",
    "MAX_MACRO_F1_LOSS", "MAX_MEAN_REGRET", "MIN_ACTION_SHARE",
    "P_ACTIONS", "PACKAGE", "QRE_GAIN_MARGINS", "QRE_STEPS",
    "QRE_TEMPERATURE", "ROLLOUT_DIR", "ROOT", "SOURCE",
)

