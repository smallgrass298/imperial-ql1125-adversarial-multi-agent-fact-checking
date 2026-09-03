"""Print the V11.5 sequential Router result."""

import json

from .config import ARTIFACT_DIR


def _show_delta(values):
    return {key: round(value, 6) for key, value in values.items()}


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    print("=== V11.5 sequential observable-report Router ===\n")
    if not path.exists():
        print("Selection is not available yet.")
        return
    summary = json.loads(path.read_text())
    print(f"Game form: {summary['game_form']}")
    print(f"Fixed reference: {summary['fixed_reference_cell']}")
    margins = summary["train_oof_margin_selection"]
    print(
        "Train-OOF selected margins: "
        f"P={margins['selected_p_margin']}, A={margins['selected_a_margin']}"
    )
    print("\nTrain OOF Dynamic minus Fixed:")
    print(json.dumps(_show_delta(summary["train_oof_dynamic_minus_fixed"]), indent=2))
    print("\nTrain OOF routing:")
    print(json.dumps(summary["train_oof_routing"], indent=2))
    print("\nValidation Dynamic minus Fixed:")
    print(json.dumps(_show_delta(summary["validation_dynamic_minus_fixed"]), indent=2))
    print("\nValidation routing:")
    print(json.dumps(summary["validation_routing"], indent=2))
    print("\nTrain OOF checks:")
    print(json.dumps(summary["train_oof_checks"], indent=2))
    print("\nValidation checks:")
    print(json.dumps(summary["validation_checks"], indent=2))
    print(f"\nCorrection gate remains safe: {summary['correction_gate_remains_safe']}")
    print(f"READY_FOR_TEST_CANDIDATE={summary['ready_for_test_candidate']}")
    print("No test job is included.")


if __name__ == "__main__":
    main()
