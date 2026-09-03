from __future__ import annotations

from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ARTIFACT_DIR = PACKAGE / "artifacts"

FOLDS = 5
INNER_FOLDS = 4
SEED = 15101
RIDGE_ALPHA = 8.0
TEXT_DIMENSION = 48

# Declared before this diagnostic is run.  Thresholds are selected only inside
# each outer training fold; the held-out claim never chooses its own threshold.
BENEFIT_MARGINS = (0.0, 0.01, 0.025, 0.05, 0.10, float("inf"))
HARM_LIMITS = (0.20, 0.35, 0.50, 0.65, 1.01)
MAX_HARMFUL_SWITCH_RATE = 0.20
MAX_ACCURACY_LOSS = 0.005
MAX_FEVER_LOSS = 0.01

MODEL_NAMES = ("LLAMA_A", "QWEN_A")
ACTIVE_ACTIONS = ("A-LABEL-CHALLENGE", "A-EVIDENCE-CHALLENGE")

