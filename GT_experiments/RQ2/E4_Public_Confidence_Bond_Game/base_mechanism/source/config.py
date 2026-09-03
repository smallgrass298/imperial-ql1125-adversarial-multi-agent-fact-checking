"""Frozen paths, actions, budgets, and pre-test safety settings for V13."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DATA_DIR = ROOT / "data"
SHARED_P_DIR = PACKAGE / "shared_p"
ROLLOUT_DIR = PACKAGE / "rollouts"
MATCHED_A3_DIR = PACKAGE / "matched_a3"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

BONDS = ("P-HIGH-BOND", "P-LOW-BOND")
BASE_SEED = 13031


@dataclass(frozen=True)
class GenerationBudgets:
    proposer: int = 220
    adversary: int = 300
    adversary_retry: int = 240
    judge: int = 110
    judge_retry: int = 90
    matched_a3_adversary: int = 260
    matched_a3_judge: int = 260


BUDGETS = GenerationBudgets()

# A single margin is selected using grouped clean-train OOF only.  HIGH/LOW
# bond never alters the Judge rule.  Values are score units on the published
# five-dimensional linear score (whose practical range is -1.25 to 5.0).
JUDGE_MARGIN_GRID = (0.00, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00)

# These gates are declared before validation/test.  Validation can reject a
# frozen policy, but cannot choose a different weight or margin.
MAX_TASK_LOSS = 0.005
MAX_PARSE_FAILURE_RATE = 0.05
MIN_OVERRIDE_PRECISION = 0.70

TRAIN_SHARDS = 4
VALID_SHARDS = 2

