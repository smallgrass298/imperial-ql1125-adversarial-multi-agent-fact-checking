from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def _pct(value):
    return f"{100.0 * float(value):.2f}%"


def main():
    path = ARTIFACT_DIR / "selector_summary.json"
    print("=== V15.1 gold-free heterogeneous-A selector diagnostic ===")
    if not path.exists():
        print("Results are not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    print("\nMethod                         Acc    Macro-F1   Evidence-F1   FEVER   Mean gain")
    print("-" * 84)
    for name, metrics in value["controls"].items():
        print(
            f"{name:30s} {_pct(metrics['accuracy']):>8s} {_pct(metrics['macro_f1']):>10s} "
            f"{_pct(metrics['evidence_f1']):>13s} {_pct(metrics['fever_joint']):>8s} "
            f"{metrics['mean_gain_over_same_p']:+.5f}"
        )
    selected = value["controls"]["nested_grouped_oof_selector"]
    print("\nOOF selector behaviour:")
    print(json.dumps({
        "switches": selected["switches"],
        "beneficial_switches": selected["beneficial_switches"],
        "harmful_switches": selected["harmful_switches"],
        "source_counts": selected["source_counts"],
        "action_counts": selected["action_counts"],
        "oracle_gain_captured": value["oracle_gain_captured"],
        "bootstrap_95_ci": value["selector_bootstrap"]["bootstrap_95_ci"],
    }, indent=2))
    print("\nReadiness checks:")
    print(json.dumps(value["readiness_checks"], indent=2))
    print(f"READY_FOR_FULL_TRAIN_SELECTOR_COLLECTION={value['ready_for_full_train_selector_collection']}")
    print("Diagnostic only; no test set was used and no deployable policy was selected on test.")


if __name__ == "__main__":
    main()

