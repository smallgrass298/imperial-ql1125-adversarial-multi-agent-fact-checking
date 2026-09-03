from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def pct(value):
    return f"{100.0 * float(value):.2f}%"


def main():
    path = ARTIFACT_DIR / "summary.json"
    print("=== V15.3 two-stage opportunity + candidate selector ===")
    if not path.exists():
        print("Results are not available yet.")
        return
    value = json.loads(path.read_text())
    rows = [
        ("Same-P", value["same_p"]["validation"]),
        ("One-stage", value["one_stage"]["validation"]),
        ("Two-stage", value["two_stage"]["validation"]),
        ("Final Oracle", value["oracles"]["validation_final_after_judge"]),
        ("Direct Oracle", value["oracles"]["validation_direct_before_judge"]),
    ]
    print("\nValidation method        Acc    Macro-F1   Ev-F1   FEVER   mean gain  active  harmful")
    print("-" * 92)
    for name, row in rows:
        print(
            f"{name:20s} {pct(row['accuracy']):>8s} {pct(row['macro_f1']):>10s} "
            f"{pct(row['evidence_f1']):>8s} {pct(row['fever_joint']):>8s} "
            f"{row['mean_gain_over_same_p']:+.5f} {row['active_candidates']:7d} {row['harmful']:8d}"
        )
    print("\nOpportunity model:")
    print(json.dumps(value["opportunity_model"], indent=2))
    print("\nFrozen two-stage configuration:")
    print(json.dumps(value["two_stage"]["frozen_configuration"], indent=2))
    print("\nTwo-stage validation bootstrap:")
    print(json.dumps(value["two_stage"]["validation_bootstrap"], indent=2))
    print("\nReadiness checks:")
    print(json.dumps(value["readiness_checks"], indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={value['ready_for_test_candidate']}")
    print("No test was run.")


if __name__ == "__main__":
    main()

