from __future__ import annotations

from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ARTIFACTS = PACKAGE / "artifacts"
TABLES = PACKAGE / "tables"
FIGURES = PACKAGE / "figures"
LOGS = PACKAGE / "logs"

V15 = Path("game_theory_experiments_v15_final_dynamic_paj")
V151 = Path("game_theory_experiments_v15_1_hetero_selector")
V152 = Path("game_theory_experiments_v15_2_selector_diagnosis")
V153 = Path("game_theory_experiments_v15_3_two_stage_selector")

ROBUSTNESS_SEEDS = tuple(range(151, 171))
BOOTSTRAP_ITERATIONS = 5000
