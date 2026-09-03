"""Frozen configuration for the independent V6.1 experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
ROLLOUT_DIR = PACKAGE_DIR / "rollouts"
ARTIFACT_DIR = PACKAGE_DIR / "artifacts"
RESULTS_DIR = PACKAGE_DIR / "results"
LOG_DIR = PACKAGE_DIR / "logs"

PROPOSER_ACTIONS = (
    "P-DIRECT",
    "P-COVERAGE",
    "P-BOUNDARY",
)

ADVERSARY_ACTIONS = (
    "A-ACCEPT",
    "A-LABEL",
    "A-COUNTER",
    "A-MISSING",
)

VALID_LABELS = {0, 1, 2}
AUDIT_DECISIONS = {"ACCEPT", "CHALLENGE", "REPAIR"}


@dataclass(frozen=True)
class GenerationBudgets:
    proposer: int = 280
    adversary: int = 340
    arbiter: int = 320


@dataclass(frozen=True)
class ViewConfig:
    # Zero means that P receives every non-leaking sentence retained by the
    # common 600-word preprocessing. V6's 14-sentence cap hid evidence on most
    # claims and was not comparable with A3.
    proposer_sentences: int = 0
    adversary_sentences: int = 20
    min_shared_sentences: int = 3


@dataclass(frozen=True)
class LinearPayoffWeights:
    # Proposer-local reward.
    p_label_correct: float = 0.85
    p_evidence_precision: float = 0.10
    p_evidence_recall: float = 0.35
    p_fever: float = 0.45
    p_invalid_citation: float = 0.50
    p_generation_cost: float = 0.03

    # Adversary-local reward.
    a_valid_correction: float = 1.40
    a_correct_accept: float = 0.35
    a_helpful_repair: float = 0.90
    a_evidence_gain: float = 1.10
    a_evidence_loss: float = 0.90
    a_unhelpful_repair: float = 0.80
    a_baseless_challenge: float = 1.40
    a_missed_error: float = 1.20
    a_ineffective_challenge: float = 1.00
    a_protocol_invalid: float = 0.50
    a_audit_cost: float = 0.08

    # Shared task reward received by both players.
    shared_label_correct: float = 1.00
    shared_evidence_precision: float = 0.08
    shared_evidence_recall: float = 0.35
    shared_fever: float = 0.60
    shared_cost: float = 0.03


DEFAULT_BUDGETS = GenerationBudgets()
DEFAULT_VIEW = ViewConfig()
PAYOFF_WEIGHTS = LinearPayoffWeights()

# These are learning hyperparameters, not payoff weights. They remain frozen
# before test. Ridge is used to avoid the HPC sklearn/NumPy module conflict.
RIDGE_ALPHAS = (1.0, 3.0, 10.0, 30.0)
BELIEF_L2 = 0.02
BELIEF_STEPS = 1200
BELIEF_LEARNING_RATE = 0.05
QRE_TEMPERATURE_A = 0.25
QRE_TEMPERATURE_P = 0.25

# A's three audit actions are trained as gains relative to zero-call ACCEPT.
# Auditing is deployed only when its predicted gain clears this frozen margin.
AUDIT_MIN_PREDICTED_GAIN = 0.03

# Validation gate. Unlike V6, V6.1 checks all headline task metrics against
# both the train-selected fixed pair and the exact dynamic P-only reports.
# These tolerances were frozen before another test run.
MAX_VALID_ACCURACY_LOSS = 0.005
MAX_VALID_MACRO_F1_LOSS = 0.005
MAX_VALID_EVIDENCE_F1_LOSS = 0.005
MAX_VALID_FEVER_LOSS = 0.005
MAX_PROTOCOL_INVALID_RATE = 0.05
MIN_P_ACTIONS_USED = 2
MIN_A_ACTIONS_USED = 2

# Small pure-Python hashed text representation: enough context for routing,
# without an embedding job or sklearn/scipy dependency on HPC.
HASHED_TEXT_DIM = 48
