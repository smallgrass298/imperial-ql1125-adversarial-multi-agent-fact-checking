"""Print a compact summary of V5 validation selection and optional test results."""

from __future__ import annotations

import json
from pathlib import Path

from .config import ARTIFACT_DIR, RESULTS_DIR


def _load(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _print_block(title: str, value) -> None:
    print(f"\n{title}")
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                item = json.dumps(item, ensure_ascii=False)
            print(f"  {key}: {item}")
    else:
        print(f"  {value}")


def main() -> None:
    selection = _load(ARTIFACT_DIR / "selection_summary.json")
    test_files = sorted(RESULTS_DIR.glob("*_test_summary_A3-GT-v5.json"))

    print("=== A3-GT-V5 full-game results ===")
    if selection is None:
        print("\nValidation selection is not available yet.")
    else:
        _print_block("Selected configuration", selection["best_config"])
        _print_block("Validation metrics", selection["best_metrics"])
        _print_block(
            "Fixed-pair and Oracle diagnostics",
            selection["best_fixed_and_oracle"],
        )
        _print_block("Empirical game / Nash diagnostic", selection["empirical_game"])
        print(
            f"\nCompared {selection['n_configurations']} offline configurations; "
            "the test set was not used."
        )

    if not test_files:
        print("\nTest result: not run (expected before validation review).")
    else:
        test = _load(test_files[-1])
        _print_block(f"Test metrics ({test_files[-1].name})", test["metrics"])


if __name__ == "__main__":
    main()
