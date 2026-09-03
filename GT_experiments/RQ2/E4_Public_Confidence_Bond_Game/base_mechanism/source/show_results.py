"""Print a concise V13 result summary without changing any policy."""

from __future__ import annotations

import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent


def _print(title: str, value) -> None:
    print(f"\n{title}:")
    print(json.dumps(value, indent=2, sort_keys=True))


def main() -> None:
    path = PACKAGE / "artifacts" / "selection_summary.json"
    print("=== V13 A3-GT confidence-bonded PAJ ===")
    if not path.exists():
        print("Results are not available yet. The train/validation fit has not completed.")
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    main_game = summary["main_bonded_game"]
    backup = summary["fixed_bond_a_dynamic_backup"]
    _print("Data and information boundary", {
        "data": summary["data"],
        "information_policy": summary["information_policy"],
    })
    _print("Bond calibration", {
        "temperature": summary["bond_calibration"]["temperature"],
        "calibration_safe_for_high_bond": summary["bond_calibration"][
            "calibration_safe_for_high_bond"
        ],
        "fallback_all_low": summary["bond_calibration"]["fallback_all_low"],
        "oof_calibrated": summary["bond_calibration"]["oof_diagnostics"]["calibrated"],
        "oof_constant_baseline": summary["bond_calibration"]["oof_diagnostics"][
            "constant_baseline"
        ],
    })
    _print("Main train-only selection", {
        "status": main_game["selection_status"],
        "margin": main_game["selected_margin_on_train_oof"],
        "bond_counts": main_game["train_oof_bond_counts"],
    })
    _print("Main validation (frozen)", main_game["validation_frozen"])
    _print("Main matched A3 comparison", main_game["matched_a3_validation"])
    _print("Main readiness", main_game["readiness_checks"])
    _print("Backup train-only selection", {
        "status": backup["selection_status"],
        "bond": backup["selected_bond_on_train"],
        "margin": backup["selected_margin_on_train"],
    })
    _print("Backup validation (frozen)", backup["validation_frozen"])
    _print("Backup matched A3 comparison", backup["matched_a3_validation"])
    _print("Backup readiness", backup["readiness_checks"])
    _print(
        "Restricted aggregate best-response diagnostic",
        summary["restricted_empirical_game"][
            "train_restricted_best_response_diagnostic"
        ],
    )
    _print(
        "Contextual regret",
        summary["restricted_empirical_game"]["contextual_policy_regret"],
    )
    print(f"\nREADY_FOR_MAIN_TEST={main_game['ready_for_test_candidate']}")
    print(f"READY_FOR_BACKUP_TEST={backup['ready_for_test_candidate']}")
    print(f"READY_FOR_ANY_TEST_CANDIDATE={summary['ready_for_any_test_candidate']}")
    print(f"RECOMMENDED_TEST_BRANCH={summary['recommended_test_branch']}")
    print("No test result is reported here.")


if __name__ == "__main__":
    main()
