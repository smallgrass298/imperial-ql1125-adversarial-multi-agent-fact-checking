from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v8_5_shortlist_game"
TRAIN_ROLLOUT = SOURCE / "rollouts" / "train_game.jsonl"
VALID_ROLLOUT = SOURCE / "rollouts" / "valid_game.jsonl"
TEST_TSV = ROOT / "data" / "politihop_test.tsv"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"
EMBEDDING_CACHE = ARTIFACT_DIR / "semantic_text_embeddings.pkl"

ACTIONS = ("ADD", "REMOVE")
ALPHAS = (10.0, 30.0, 100.0, 300.0)
THRESHOLDS = (-0.05, -0.02, 0.0, 0.01, 0.02, 0.04, 0.06, 0.10, 0.15)
MIN_OOF_EDITS = 8
