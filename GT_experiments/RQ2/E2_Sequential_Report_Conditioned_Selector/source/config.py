"""Frozen configuration for the V11.5 Router-only experiment."""

from pathlib import Path

from game_theory_experiments_v11_independent_debate.config import (
    A_ACTIONS,
    CELL_ACTIONS,
    FOLDS,
    MAX_ACCURACY_LOSS,
    MAX_EVIDENCE_F1_LOSS,
    MAX_FEVER_LOSS,
    MAX_MACRO_F1_LOSS,
    MAX_MEAN_REGRET,
    MIN_ACTION_SHARE,
    P_ACTIONS,
)


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
SOURCE = ROOT / "game_theory_experiments_v11_3_grounded_disagreement_game"
TRAIN_GAME = SOURCE / "rollouts" / "train_gated_game.jsonl"
VALID_GAME = SOURCE / "rollouts" / "valid_gated_game.jsonl"
SOURCE_CORRECTION_SUMMARY = SOURCE / "artifacts" / "correction_gate_summary.json"

ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"
EMBEDDING_CACHE = ARTIFACT_DIR / "claim_pool_p_report_embeddings.pkl"
SEED_EMBEDDING_CACHE = (
    ROOT / "game_theory_experiments_v11_4_relative_semantic_router"
    / "artifacts" / "claim_pool_embeddings.pkl"
)
PROJECTOR_PATH = ARTIFACT_DIR / "train_semantic_projectors.pkl"

PCA_DIMENSIONS = 12
ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0)
GAIN_MARGINS = (0.0, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 1.0e9)
P_TEMPERATURE = 0.20
A_TEMPERATURE = 0.20

__all__ = (
    "A_ACTIONS", "ALPHAS", "ARTIFACT_DIR", "A_TEMPERATURE",
    "CELL_ACTIONS", "EMBEDDING_CACHE", "FOLDS", "GAIN_MARGINS",
    "LOG_DIR", "MAX_ACCURACY_LOSS", "MAX_EVIDENCE_F1_LOSS",
    "MAX_FEVER_LOSS", "MAX_MACRO_F1_LOSS", "MAX_MEAN_REGRET",
    "MIN_ACTION_SHARE", "P_ACTIONS", "PCA_DIMENSIONS", "PROJECTOR_PATH",
    "P_TEMPERATURE", "ROOT", "SEED_EMBEDDING_CACHE", "SOURCE",
    "SOURCE_CORRECTION_SUMMARY", "TRAIN_GAME", "VALID_GAME",
)

