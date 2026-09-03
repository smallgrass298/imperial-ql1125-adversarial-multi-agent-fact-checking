"""Frozen V11.7 paths, actions, and generation budgets."""

from pathlib import Path

from game_theory_experiments_v11_independent_debate.config import A_ACTIONS, P_ACTIONS


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_3_grounded_disagreement_game" / "rollouts"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

A_MAX_TOKENS = 360
RETRY_MAX_TOKENS = 320
DEFENSE_MAX_TOKENS = 220
ARBITER_MAX_TOKENS = 240

__all__ = (
    "A_ACTIONS", "A_MAX_TOKENS", "ARBITER_MAX_TOKENS", "ARTIFACT_DIR",
    "DEFENSE_MAX_TOKENS", "LOG_DIR", "PACKAGE", "P_ACTIONS",
    "RETRY_MAX_TOKENS", "ROLLOUT_DIR", "ROOT", "SOURCE",
)
