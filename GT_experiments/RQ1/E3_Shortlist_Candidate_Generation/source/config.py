from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
ROLLOUT_DIR = PACKAGE_DIR / "rollouts"
ARTIFACT_DIR = PACKAGE_DIR / "artifacts"
RESULTS_DIR = PACKAGE_DIR / "results"
LOG_DIR = PACKAGE_DIR / "logs"

SOURCE_ROLLOUT_DIR = REPO_ROOT / "game_theory_experiments_v8_2_dynamic" / "rollouts"
RANKER_ARTIFACT = REPO_ROOT / "game_theory_experiments_v8_4_candidate_ranker" / "artifacts" / "candidate_ranker_summary.json"

P_ACTION = "P-FALSIFY"
A_ACTIONS = ("A-ACCEPT", "A-COMPLETE", "A-PRUNE")
AUDIT_ACTIONS = ("A-COMPLETE", "A-PRUNE")
SHORTLIST_SIZES = {"A-COMPLETE": 5, "A-PRUNE": 3}


@dataclass(frozen=True)
class Budgets:
    adversary: int = 180
    verifier: int = 180


DEFAULT_BUDGETS = Budgets()
RIDGE_ALPHAS = (3.0, 10.0, 30.0, 100.0)
THRESHOLDS = (-0.02, 0.0, 0.01, 0.03, 0.05, 0.08)

