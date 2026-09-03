from __future__ import annotations

import json

from .diagnose import ARTIFACT_DIR


def _pct(value):
    return f"{100.0 * float(value):.2f}%"


def main():
    path = ARTIFACT_DIR / "diagnosis.json"
    print("=== V15.2 heterogeneous selector failure attribution ===")
    if not path.exists():
        print("Results are not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    print("\nCandidate quality by model/action:")
    for name, row in value["candidate_quality_by_model_action"].items():
        print(
            f"{name:38s} valid={row['valid_changes']:3d} beneficial={row['beneficial']:3d} "
            f"harmful={row['harmful']:3d} mean_gain={row['mean_contribution']:+.5f}"
        )
    print("\nJudge discrimination:")
    print(json.dumps(value["judge_diagnostics"], indent=2))
    print("\nFull-selector opportunity funnel:")
    print(json.dumps(value["selector_funnel"], indent=2))
    print("\nNested grouped-OOF ablations:")
    print("subset                   Acc     Ev-F1    FEVER    mean gain  switches  harmful")
    print("-" * 82)
    for name, row in value["nested_grouped_oof_ablations"].items():
        print(
            f"{name:22s} {_pct(row['accuracy']):>8s} {_pct(row['evidence_f1']):>9s} "
            f"{_pct(row['fever_joint']):>8s} {row['mean_gain_over_same_p']:+.5f} "
            f"{row['switches']:9d} {row['harmful_switches']:8d}"
        )
    print("\nDiagnostic only. These ablations do not select or authorise a test policy.")


if __name__ == "__main__":
    main()

