"""Frozen paths, budgets, and linear contribution-payoff weights."""

from dataclasses import dataclass
from pathlib import Path

from game_theory_experiments_v11_independent_debate.config import (
    A_ACTIONS,
    ALPHAS,
    CELL_ACTIONS,
    FOLDS,
    P_ACTIONS,
)


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_3_grounded_disagreement_game" / "rollouts"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
ROUTER_ARTIFACT_DIR = ARTIFACT_DIR / "router"
LOG_DIR = PACKAGE / "logs"

A_MAX_TOKENS = 360
DEFENSE_MAX_TOKENS = 220
ARBITER_MAX_TOKENS = 240
ARBITER_MIN_CONFIDENCE = 3.0


@dataclass(frozen=True)
class ContributionWeights:
    # P's individual interest.
    p_label_correct: float = 0.90
    p_evidence_precision: float = 0.20
    p_evidence_recall: float = 0.40
    p_fever: float = 0.55
    p_cost: float = 0.04

    # A is paid mainly for improving the deployed decision over P alone.
    a_realised_positive: float = 1.80
    a_realised_harmful: float = 2.30
    a_potential_positive: float = 0.40
    a_potential_harmful: float = 0.80
    a_correct_confirmation: float = 0.25
    a_missed_wrong_p: float = 0.80
    a_baseless_correction: float = 0.60
    a_evidence_precision: float = 0.10
    a_evidence_recall: float = 0.15
    a_cost: float = 0.05

    # Team interest in the final deployed output.
    shared_label_correct: float = 1.00
    shared_evidence_precision: float = 0.15
    shared_evidence_recall: float = 0.40
    shared_fever: float = 0.70
    shared_cost: float = 0.04


PAYOFFS = ContributionWeights()

__all__ = (
    "A_ACTIONS", "ALPHAS", "ARBITER_MAX_TOKENS",
    "ARBITER_MIN_CONFIDENCE", "ARTIFACT_DIR", "A_MAX_TOKENS",
    "CELL_ACTIONS", "DEFENSE_MAX_TOKENS", "FOLDS", "LOG_DIR",
    "PACKAGE", "PAYOFFS", "P_ACTIONS", "ROLLOUT_DIR", "ROOT",
    "ROUTER_ARTIFACT_DIR", "SOURCE",
)

