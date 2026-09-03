"""Frozen V11.6.2 paths and budgets."""

from pathlib import Path

from game_theory_experiments_v11_independent_debate.config import (
    A_ACTIONS,
    CELL_ACTIONS,
    P_ACTIONS,
)


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_3_grounded_disagreement_game" / "rollouts"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
ROUTER_ARTIFACT_DIR = ARTIFACT_DIR / "router"
LOG_DIR = PACKAGE / "logs"

A_MAX_TOKENS = 300
RETRY_MAX_TOKENS = 260
DEFENSE_MAX_TOKENS = 220
ARBITER_MAX_TOKENS = 240
PROTOCOL_INVALID_PENALTY = 1.0

__all__ = (
    "A_ACTIONS", "ARBITER_MAX_TOKENS", "ARTIFACT_DIR", "A_MAX_TOKENS",
    "CELL_ACTIONS", "DEFENSE_MAX_TOKENS", "LOG_DIR", "PACKAGE",
    "P_ACTIONS", "PROTOCOL_INVALID_PENALTY", "RETRY_MAX_TOKENS",
    "ROLLOUT_DIR", "ROOT", "ROUTER_ARTIFACT_DIR", "SOURCE",
)

