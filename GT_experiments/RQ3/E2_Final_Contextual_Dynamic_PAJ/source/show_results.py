from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def pct(value):
    return f"{100*float(value):.2f}%"


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    print("=== V15 final contextual sequential PAJ ===")
    if not path.exists():
        print("Results are not available yet.")
        return
    summary = json.loads(path.read_text())
    valid = summary["validation"]
    print(f"Game form: {summary['method']['game_form']}")
    print(f"Fixed reference: {' | '.join(summary['fixed_reference']['pair'])}")
    print(f"Selected margins: {summary['selected_margins']}")
    print()
    print(f"{'metric':<24}{'Same-P':>12}{'Fixed':>12}{'Dynamic':>12}")
    for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint"):
        print(f"{key:<24}{pct(valid['same_p'][key]):>12}{pct(valid['fixed'][key]):>12}{pct(valid['dynamic'][key]):>12}")
    print("\nP actions:", valid["dynamic"]["p_action_counts"])
    print("A actions:", valid["dynamic"]["a_action_counts"])
    print("Sources:", valid["dynamic"].get("source_counts", {}))
    matched = summary.get("matched_a3_validation")
    if matched:
        print("\nMatched A3 (exact shared P-DIRECT report):")
        for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint"):
            print(f"  {key:<20}{pct(matched[key]):>10}")
        print(
            "Dynamic minus Matched A3:",
            json.dumps(summary.get("dynamic_minus_matched_a3_validation"), indent=2),
        )
    print("\nDynamic minus Same-P:", json.dumps(valid["dynamic_minus_same_p"], indent=2))
    print("Dynamic minus Fixed:", json.dumps(valid["dynamic_minus_fixed"], indent=2))
    print("Causal funnel:", json.dumps(summary.get("causal_funnel", {}), indent=2))
    print("Validation regret diagnostic:", json.dumps(summary.get("validation_contextual_regret", {}), indent=2))
    print("Checks:", json.dumps(summary["readiness"], indent=2))
    confirmed = summary["readiness"].get("effective_contextual_dynamic_game_confirmed", False)
    print(
        "\nConclusion:",
        "effective contextual dynamic game CONFIRMED on train-OOF + validation"
        if confirmed
        else "effective contextual dynamic game NOT confirmed; inspect the failed gates",
    )
    print("\nThe historical 200-test remains diagnostic-only because it has been repeatedly reused.")


if __name__ == "__main__":
    main()
