"""Print the decision-relevant V9 P audit results."""

from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def _pp(value):
    print(json.dumps(value, indent=2))


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    print("=== V9 P-strategy feasibility audit (train/validation only) ===")
    if not path.exists():
        print("Result not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    print("\nInput and split audit:")
    _pp({"split": value["split_audit"], "view": value["input_view_audit"]})
    print("\nReference fixed P:")
    _pp(value["fixed_p_results"]["reference"])
    print("\nP strategy disagreement:")
    _pp(value["strategy_disagreement"])
    print("\nSelected two-P candidate and oracle headroom:")
    selected = set(value["selected_candidate_pair"])
    reference = next(
        row for row in value["pair_oracle_sensitivity"]["reference"]
        if set(row["pair"]) == selected
    )
    _pp(reference)
    print("\nGold-free two-P Router:")
    _pp(value["two_p_router"])
    print("\nReadiness checks:")
    _pp(value["readiness_checks"])
    print(
        "\nREADY_TO_REOPEN_TWO_P_IN_FULL_GAME="
        f"{value['ready_to_reopen_two_p_in_full_game']}"
    )
    print("Test was not read or run. Gold oracles above are diagnosis only.")


if __name__ == "__main__":
    main()
