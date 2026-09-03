"""Frozen pre-test configuration for V7."""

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
    "P-DECOMPOSE",
    "P-CHAIN",
    "P-FALSIFY",
)

# ACCEPT makes no additional model call. LABEL and EVIDENCE are separate so an
# evidence repair can preserve a correct proposer label.
ADVERSARY_ACTIONS = (
    "A-ACCEPT",
    "A-LABEL",
    "A-EVIDENCE",
)

VALID_LABELS = {0, 1, 2}


@dataclass(frozen=True)
class GenerationBudgets:
    proposer: int = 340
    adversary: int = 360
    arbiter: int = 360


@dataclass(frozen=True)
class LinearPayoffWeights:
    # P is rewarded for submitting a strong stand-alone report.
    p_label_correct: float = 0.90
    p_evidence_precision: float = 0.20
    p_evidence_recall: float = 0.40
    p_fever: float = 0.55
    p_invalid_citation: float = 0.80
    p_generation_cost: float = 0.03

    # A-local utility is its actual marginal contribution over the same P
    # report. Each term remains coefficient x measured feature, so the payoff
    # is linear. Negative deltas automatically punish harmful interventions.
    a_label_delta: float = 1.60
    a_evidence_f1_delta: float = 1.20
    a_fever_delta: float = 1.20
    a_protocol_invalid: float = 1.50
    a_audit_cost: float = 0.08

    # Shared task utility received by both agents.
    shared_label_correct: float = 1.00
    shared_evidence_precision: float = 0.12
    shared_evidence_recall: float = 0.40
    shared_fever: float = 0.70
    shared_cost: float = 0.03


DEFAULT_BUDGETS = GenerationBudgets()
PAYOFF_WEIGHTS = LinearPayoffWeights()

# NumPy-only learning settings. They are frozen before validation/test.
RIDGE_ALPHAS = (10.0, 30.0, 100.0)
BELIEF_L2 = 0.04
BELIEF_STEPS = 1200
BELIEF_LEARNING_RATE = 0.04
QRE_TEMPERATURE_A = 0.22
QRE_TEMPERATURE_P = 0.22

# A must clear both a predicted contribution margin and a protocol-validity
# probability. These rules prevent low-quality audits being selected merely
# because their regression score is noisy.
AUDIT_MIN_PREDICTED_GAIN = 0.06
AUDIT_MIN_PROTOCOL_VALIDITY = 0.85

# Validation safety gate. Test is not auto-submitted.
MAX_VALID_ACCURACY_LOSS = 0.005
MAX_VALID_MACRO_F1_LOSS = 0.005
MAX_VALID_EVIDENCE_F1_LOSS = 0.005
MAX_VALID_FEVER_LOSS = 0.005
MAX_PROTOCOL_INVALID_RATE = 0.05
MAX_MEAN_P_DEVIATION_GAIN = 0.20
MAX_MEAN_A_DEVIATION_GAIN = 0.20
MIN_P_ACTIONS_USED = 2
MIN_A_ACTIONS_USED = 2
