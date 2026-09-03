"""Frozen configuration for the V8 focused evidence game."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
ROLLOUT_DIR = PACKAGE_DIR / "rollouts"
ARTIFACT_DIR = PACKAGE_DIR / "artifacts"
RESULTS_DIR = PACKAGE_DIR / "results"
LOG_DIR = PACKAGE_DIR / "logs"

P_ACTION = "P-FALSIFY"
A_ACTIONS = ("A-ACCEPT", "A-LABEL", "A-COMPLETE", "A-PRUNE")
AUDIT_ACTIONS = A_ACTIONS[1:]
VALID_LABELS = {0, 1, 2}


@dataclass(frozen=True)
class GenerationBudgets:
    adversary: int = 300
    arbiter: int = 240
    proposer: int = 340


@dataclass(frozen=True)
class LinearPayoffWeights:
    # The A reward is actual change relative to the same unchanged P report.
    label_delta: float = 1.50
    evidence_precision_delta: float = 0.90
    evidence_recall_delta: float = 0.70
    evidence_f1_delta: float = 1.30
    fever_delta: float = 1.20
    invalid_protocol: float = 1.50
    rejected_proposal: float = 0.05
    audit_cost: float = 0.04

    # Shared task score. It is also linear and never enters model prompts.
    shared_label: float = 1.00
    shared_precision: float = 0.25
    shared_recall: float = 0.35
    shared_fever: float = 0.70
    shared_cost: float = 0.02


DEFAULT_BUDGETS = GenerationBudgets()
PAYOFF_WEIGHTS = LinearPayoffWeights()

RIDGE_ALPHAS = (10.0, 30.0, 100.0)
BELIEF_L2 = 0.04
BELIEF_STEPS = 1200
BELIEF_LEARNING_RATE = 0.04
QRE_TEMPERATURE = 0.22

# These grids are fixed before validation and are selected with grouped OOF
# clean-train outcomes only.
GAIN_THRESHOLDS = (0.00, 0.02, 0.05, 0.08)
VALIDITY_THRESHOLDS = (0.65, 0.75, 0.85)
MIN_OOF_AUDITS = 8
MAX_OOF_HARMFUL_RATE = 0.30
MAX_OOF_INVALID_RATE = 0.05

# Validation is a safety check, not a place for tuning.
MAX_VALID_ACCURACY_LOSS = 0.005
MAX_VALID_MACRO_F1_LOSS = 0.005
MAX_VALID_EVIDENCE_F1_LOSS = 0.005
MAX_VALID_FEVER_LOSS = 0.005

