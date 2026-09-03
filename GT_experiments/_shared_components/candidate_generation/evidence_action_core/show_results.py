"""Display V8 validation and optional test summaries."""

from __future__ import annotations

import json

from .config import ARTIFACT_DIR, RESULTS_DIR


def main():
    print("=== A3-GT-V8 focused Bayesian audit game ===")
    selection = ARTIFACT_DIR / "selection_summary.json"
    if not selection.exists():
        print("Validation selection is not available yet.")
    else:
        summary = json.loads(selection.read_text(encoding="utf-8"))
        for title, key in (
            ("Dynamic validation", "dynamic_validation"),
            ("Same P-only validation", "same_P_only_validation"),
            ("Train-selected fixed action", "train_selected_fixed_action"),
            ("Matched A3 validation", "matched_A3_validation"),
            ("Dynamic minus A3", "dynamic_minus_A3"),
            ("Bayesian diagnostics", "bayesian_diagnostics"),
            ("Validation gates", "validation_gates"),
        ):
            print(f"\n{title}:")
            print(json.dumps(summary[key], indent=2))
        print(f"\nREADY_FOR_TEST={summary['ready_for_test']}")
    tests = sorted(RESULTS_DIR.glob("*_test_summary.json")) if RESULTS_DIR.exists() else []
    if tests:
        print(f"\nLatest test: {tests[-1]}")
        print(tests[-1].read_text(encoding="utf-8"))
    else:
        print("\nV8 test result: not run.")
    controls = ARTIFACT_DIR / "offline_controls_summary.json"
    if controls.exists():
        summary = json.loads(controls.read_text(encoding="utf-8"))
        print("\nOffline fixed-action controls:")
        print(json.dumps(summary["fixed_controls"], indent=2))
        print("\nOracle validation upper bound (not deployable):")
        print(json.dumps(summary["oracle_validation_upper_bound"], indent=2))


if __name__ == "__main__":
    main()
