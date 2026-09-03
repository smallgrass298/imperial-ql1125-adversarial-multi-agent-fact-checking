from __future__ import annotations

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE_V13 = ROOT / "game_theory_experiments_v13_bonded_paj"
SHARED_P_DIR = SOURCE_V13 / "shared_p"
MATCHED_A3_DIR = SOURCE_V13 / "matched_a3"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

BONDS = ("P-HIGH-BOND", "P-LOW-BOND")
BASE_SEED = 13441
TRAIN_SHARDS = 4
VALID_SHARDS = 2

# Select configurations with grouped clean-train OOF estimates. Validation is
# used only for the final readiness check.
LOW_GAP_GRID = (0.0, 10.0, 20.0, 30.0, 40.0)
HIGH_EXTRA_GAP_GRID = (0.0, 10.0, 20.0)
MIN_SUPPORT_GRID = (50.0, 60.0, 70.0)
# These are preregistered safety requirements, not validation-tuned accuracy
# knobs.  A label-changing audit must be judged clearly correct, low-risk and
# better than P by a positive margin.  The remaining support thresholds are
# still selected from clean-train OOF within this safe action space.
JUDGE_MARGIN_GRID = (0.50, 0.75, 1.00)
MIN_JUDGE_CORE_GRID = (3.0,)
MAX_JUDGE_HARM_GRID = (2.0,)
MAX_A_EVIDENCE = 10
# Fixed public safety requirements for both action-specific candidates.
DUAL_JUDGE_MARGIN = 0.50
DUAL_MIN_JUDGE_CORE = 3.0
DUAL_MAX_JUDGE_HARM = 2.0
MIN_EVIDENCE_CHANGE = 1

MAX_TASK_LOSS = 0.005
MAX_CANDIDATE_PARSE_FAILURE_RATE = 0.05
MAX_JUDGE_PARSE_FAILURE_RATE = 0.05
MIN_OVERRIDE_PRECISION = 0.70
