from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v8_5_shortlist_game"
TRAIN_ROLLOUT = SOURCE / "rollouts" / "train_game.jsonl"
VALID_ROLLOUT = SOURCE / "rollouts" / "valid_game.jsonl"
TEST_TSV = ROOT / "data" / "politihop_test.tsv"
EMBEDDING_CACHE = ROOT / "game_theory_experiments_v8_6_semantic_edits" / "artifacts" / "semantic_text_embeddings.pkl"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

ACTIONS = ("ADD", "REMOVE")
VALUE_ALPHA = 30.0
PAIRWISE_ALPHA = 30.0
THRESHOLDS = (-0.02, 0.0, 0.01, 0.02, 0.04, 0.06, 0.10, 0.15)
MIN_OOF_EDITS = 8
UNSAFE_TARGET = -1.0
