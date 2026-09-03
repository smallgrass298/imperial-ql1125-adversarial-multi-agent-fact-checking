"""Configuration for the independent V5 full-factorial experiment."""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class GenerationBudgets:
    proposer: int = 260
    adversary: int = 320
    blind_judge: int = 260
    pair_judge: int = 360


DEFAULT_BUDGETS = GenerationBudgets()


# All candidates are fixed before the final test.  They are compared only on
# train/validation materialisations created from the same saved LLM outputs.
PAYOFF_CANDIDATES = {
    "v4_original": PayoffWeights(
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
    ),
    "label_first": PayoffWeights(
        proposer_correct=0.70,
        proposer_ev_precision=0.15,
        proposer_ev_recall=0.15,
        proposer_invalid_citation=0.50,
        valid_correction=1.50,
        correct_confirmation=0.20,
        baseless_challenge=1.20,
        missed_error=1.50,
        ineffective_challenge=0.80,
        shared_correct=0.60,
        shared_ev_precision=0.10,
        shared_ev_recall=0.10,
        shared_fever=0.15,
        shared_cost=0.05,
    ),
    "label_strict": PayoffWeights(
        proposer_correct=0.80,
        proposer_ev_precision=0.10,
        proposer_ev_recall=0.10,
        proposer_invalid_citation=0.50,
        valid_correction=1.70,
        correct_confirmation=0.10,
        baseless_challenge=1.30,
        missed_error=1.80,
        ineffective_challenge=0.90,
        shared_correct=0.65,
        shared_ev_precision=0.075,
        shared_ev_recall=0.075,
        shared_fever=0.15,
        shared_cost=0.05,
    ),
}

JUDGE_TARGETS = {
    "balanced": {
        "correct": 0.50,
        "precision": 0.20,
        "recall": 0.20,
        "fever": 0.10,
        "invalid": 0.25,
    },
    "correctness_first": {
        "correct": 0.70,
        "precision": 0.10,
        "recall": 0.10,
        "fever": 0.10,
        "invalid": 0.25,
    },
}

ROUTER_MODES = ("absolute", "relative", "pairwise")
FEATURE_MODES = ("tfidf", "tfidf_structured", "tfidf_structured_embedding")
