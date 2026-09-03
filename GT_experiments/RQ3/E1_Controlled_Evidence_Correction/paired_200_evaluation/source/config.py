from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE_POLICY = ROOT / "game_theory_experiments_v8_8_constrained_game" / "artifacts" / "policy.json"
SOURCE_TEST = ROOT / "game_theory_experiments_v8_5_1_test" / "rollouts"
SOURCE_EMBEDDINGS = ROOT / "game_theory_experiments_v8_6_test" / "artifacts" / "train_valid_test_semantic_embeddings.pkl"
SOURCE_V86_SUMMARY = ROOT / "game_theory_experiments_v8_6_test" / "results" / "v8_6_200_summary.json"
RESULT_DIR = PACKAGE / "results"
LOG_DIR = PACKAGE / "logs"
