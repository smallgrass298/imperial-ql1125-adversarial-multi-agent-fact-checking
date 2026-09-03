from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    print("=== V13.3 score-gated sequential PAJ ===")
    if not path.exists():
        print("Results are not available yet.")
        return
    summary = json.loads(path.read_text())
    print(json.dumps({
        "frozen_config": summary["frozen_config"],
        "train_oof_game_minus_same_p": summary["train_nested_oof"]["game_minus_same_p"],
        "train_oof_behaviour": summary["train_nested_oof"]["game"]["behaviour"],
        "validation_game": summary["validation_frozen"]["game"],
        "validation_game_minus_same_p": summary["validation_frozen"]["game_minus_same_p"],
        "validation_candidate_diagnostics": summary["validation_frozen"]["candidate_diagnostics"],
        "matched_a3_validation": summary["matched_a3_validation"],
        "readiness_checks": summary["readiness_checks"],
    }, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={summary['ready_for_test_candidate']}")
    print("No test result is reported here.")


if __name__ == "__main__":
    main()

