from __future__ import annotations

from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

SEED = 15301
FOLDS = 5
RIDGE_ALPHA = 8.0
TEXT_DIMENSION = 64

# Declared before validation. Selected with grouped train-OOF predictions only.
OPPORTUNITY_THRESHOLDS = (-0.01, 0.10, 0.20, 0.35, 0.50, 0.65, 1.01)
BENEFIT_MARGINS = (0.0, 0.01, 0.025, 0.05, 0.10, 1.0e9)
HARM_LIMITS = (0.20, 0.35, 0.50, 0.65, 1.01)

MAX_ACCURACY_LOSS = 0.005
MAX_MACRO_F1_LOSS = 0.005
MAX_FEVER_LOSS = 0.01
MAX_HARMFUL_SWITCH_RATE = 0.20
