"""Display V7 validation selection and optional test results."""

from __future__ import annotations

import json

from .config import ARTIFACT_DIR, RESULTS_DIR


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    print("=== A3-GT-V7 factorised Bayesian sequential game ===")
    selection = ARTIFACT_DIR / "selection_summary.json"
    if not selection.exists():
        print("Validation selection is not available yet.")
    else:
        summary = _load(selection)
        print("\nDynamic validation:")
        print(json.dumps(summary["dynamic_validation"], indent=2))
        print("\nSame selected P-only:")
        print(json.dumps(summary["same_selected_p_only"], indent=2))
        print("\nTrain-selected Fixed:")
        print(json.dumps(summary["train_selected_fixed_pair"], indent=2))
        print("\nMatched A3 on the same validation claims:")
        print(json.dumps(summary["matched_a3_validation"], indent=2))
        print("\nDynamic minus baselines:")
        print(json.dumps({
            "minus_fixed": summary["dynamic_minus_fixed"],
            "minus_p_only": summary["dynamic_minus_p_only"],
            "minus_matched_a3": summary["dynamic_minus_matched_a3"],
        }, indent=2))
        print("\nBelief calibration:")
        print(json.dumps(summary["belief_calibration"], indent=2))
        print("\nBayesian equilibrium diagnostics:")
        print(json.dumps(summary["bayesian_equilibrium"]["diagnostics"], indent=2))
        print("\nValidation gate checks:")
        print(json.dumps(summary["validation_gate_checks"], indent=2))
        print(f"\nREADY_FOR_TEST={summary['ready_for_test']}")
    tests = sorted(RESULTS_DIR.glob("*_test_summary.json")) if RESULTS_DIR.exists() else []
    if tests:
        print(f"\nLatest test: {tests[-1]}")
        print(json.dumps(_load(tests[-1]), indent=2))
    else:
        print("\nTest result: not run.")


if __name__ == "__main__":
    main()
