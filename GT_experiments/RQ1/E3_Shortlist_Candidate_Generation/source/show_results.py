from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def main():
    print("=== V8.5 shortlist-constrained A game ===")
    path = ARTIFACT_DIR / "selection_summary.json"
    if not path.exists():
        print(f"Missing {path}")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    for title, key in (
        ("Dynamic validation", "dynamic_validation"),
        ("Same P-only", "same_P_only_validation"),
        ("Dynamic minus P-only", "dynamic_minus_P_only"),
        ("Generated-candidate oracle", "generated_candidate_oracle_validation"),
        ("Train-selected fixed", "train_selected_fixed"),
        ("Train OOF gate", "train_oof_selected"),
    ):
        print(f"\n{title}:")
        print(json.dumps(value[key], indent=2))
    print(f"\nREADY_FOR_TEST={value['ready_for_test']}")
    print("No test job is included or submitted.")


if __name__ == "__main__":
    main()

