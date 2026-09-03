"""Print the current V6.1 validation selection and optional test summary."""

from __future__ import annotations

import json
from pathlib import Path

from .config import ARTIFACT_DIR, RESULTS_DIR


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    print("=== A3-GT-V6.1 robust Bayesian adversarial evidence game ===")
    selection = _load(ARTIFACT_DIR / "selection_summary.json")
    if selection is None:
        print("Validation policy is not available yet.")
    else:
        print("\nDynamic validation:")
        print(json.dumps(selection["dynamic_validation"], indent=2))
        print("\nThe same selected P reports before A/J intervention:")
        print(json.dumps(selection["dynamic_p_only_validation"], indent=2))
        print("\nTrain-selected fixed reference:")
        print(json.dumps(selection["train_selected_fixed_pair"], indent=2))
        print("\nBelief calibration:")
        print(json.dumps(selection["belief_calibration"], indent=2))
        print("\nEquilibrium diagnostics:")
        print(json.dumps(selection["equilibrium_diagnostics"], indent=2))
        print("\nValidation gate checks:")
        print(json.dumps(selection["validation_gate_checks"], indent=2))
        print(f"\nREADY_FOR_TEST={selection['ready_for_test']}")
    tests = sorted(RESULTS_DIR.glob("*_test_summary.json")) if RESULTS_DIR.exists() else []
    if tests:
        print(f"\nLatest test: {tests[-1]}")
        print(json.dumps(_load(tests[-1]), indent=2))
    else:
        print("\nTest result: not run.")


if __name__ == "__main__":
    main()
