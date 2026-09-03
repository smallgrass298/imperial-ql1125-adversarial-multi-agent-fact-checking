from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v8_5_shortlist_game"
ROLLOUT_DIR = SOURCE / "rollouts"
SOURCE_ARTIFACT_DIR = SOURCE / "artifacts"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"
TEST_TSV = ROOT / "data" / "politihop_test.tsv"

ACTIONS = ("A-COMPLETE", "A-PRUNE")
ALPHAS = (3.0, 10.0, 30.0, 100.0)
THRESHOLDS = (-0.02, 0.0, 0.01, 0.03, 0.05, 0.08, 0.12)

