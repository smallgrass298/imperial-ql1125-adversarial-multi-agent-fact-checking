"""Show the V11.6.3 offline gate and sequential dynamic-game result."""

from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    print("=== V11.6.3 selective sequential game ===\n")
    if not path.exists():
        print("Offline selection is not available yet.")
        return
    summary = json.loads(path.read_text())
    print(json.dumps({
        "game_form": summary["game_form"],
        "player_choice_rule": summary["player_choice_rule"],
        "fixed_reference_cell": summary["fixed_reference_cell"],
        "correction_gate": {
            "selected_margin": summary["correction_gate"]["selected_margin"],
            "train_oof": summary["correction_gate"]["train_oof"],
            "validation": summary["correction_gate"]["validation"],
        },
        "a_router": {
            "fixed_action": summary["a_router"]["fixed_action"],
            "selected_joint_guard_margin": summary["a_router"]["selected_joint_guard_margin"],
            "train_oof": summary["a_router"]["train_oof"],
            "validation": summary["a_router"]["validation"],
        },
        "p_router": {
            "fixed_action": summary["p_router"]["fixed_action"],
            "selected_joint_guard_margin": summary["p_router"]["selected_joint_guard_margin"],
        },
        "train_oof_dynamic_minus_fixed": summary["train_oof_dynamic_minus_fixed"],
        "train_oof_routing": summary["train_oof_routing"],
        "validation_dynamic_minus_fixed": summary["validation_dynamic_minus_fixed"],
        "validation_routing": summary["validation_routing"],
        "train_ready": summary["train_ready"],
        "validation_ready": summary["validation_ready"],
        "ready_for_test_candidate": summary["ready_for_test_candidate"],
    }, indent=2))
    print("\nNo LLM recollection and no test job are included.")


if __name__ == "__main__":
    main()
