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
PAIRWISE_ALPHA = 30.0
BENEFIT_STEPS = 1000
BENEFIT_L2 = 0.04
BENEFIT_THRESHOLDS = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90)
MIN_OOF_EDITS = 8
