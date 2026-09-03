from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE_TEST = ROOT / "game_theory_experiments_v8_5_1_test"
SOURCE_POLICY = ROOT / "game_theory_experiments_v8_6_semantic_edits" / "artifacts" / "policy.json"
SOURCE_EMBEDDINGS = ROOT / "game_theory_experiments_v8_6_semantic_edits" / "artifacts" / "semantic_text_embeddings.pkl"
ARTIFACT_DIR = PACKAGE / "artifacts"
RESULT_DIR = PACKAGE / "results"
LOG_DIR = PACKAGE / "logs"
TEST_EMBEDDINGS = ARTIFACT_DIR / "train_valid_test_semantic_embeddings.pkl"
TEST_SHARDS = 4
TEST_SIZE = 200
