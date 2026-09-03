"""Central configuration for the independent V4 experiment package."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from game_theory_experiments_v2.metrics import PayoffWeights


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
ROLLOUT_DIR = PACKAGE_DIR / "rollouts"
ARTIFACT_DIR = PACKAGE_DIR / "artifacts"
RESULTS_DIR = PACKAGE_DIR / "results"

PROPOSER_STRATEGIES = (
    "PS-DIRECT",
    "PS-DECOMPOSE",
    "PS-BOUNDARY",
    "PS-CHAIN",
)

ADVERSARY_STRATEGIES = (
    "AS-INDEPENDENT",
    "AS-BOUNDARY",
    "AS-FALSIFY",
    "AS-EVIDENCE",
)

VALID_LABELS = {0, 1, 2}


# These weights are frozen before strategy training.  In particular, passive
# confirmation has a deliberately smaller reward than correction because most
# Proposer outputs are already correct.
V4_PAYOFF_WEIGHTS = PayoffWeights(
    proposer_correct=0.50,
    proposer_ev_precision=0.25,
    proposer_ev_recall=0.25,
    proposer_invalid_citation=0.50,
    valid_correction=1.50,
    correct_confirmation=0.30,
    baseless_challenge=1.00,
    missed_error=1.20,
    ineffective_challenge=0.80,
    shared_correct=0.35,
    shared_ev_precision=0.15,
    shared_ev_recall=0.15,
    shared_fever=0.25,
    shared_cost=0.10,
)


@dataclass(frozen=True)
class GenerationBudgets:
    proposer: int = 240
    adversary: int = 300
    judge: int = 300


DEFAULT_BUDGETS = GenerationBudgets()


def manifest():
    return {
        "version": __version__ if "__version__" in globals() else "4.0.0",
        "proposer_strategies": list(PROPOSER_STRATEGIES),
        "adversary_strategies": list(ADVERSARY_STRATEGIES),
        "payoff_weights": asdict(V4_PAYOFF_WEIGHTS),
        "generation_budgets": asdict(DEFAULT_BUDGETS),
    }
