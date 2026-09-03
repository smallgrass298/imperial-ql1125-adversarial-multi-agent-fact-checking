"""Display the concise V11.8 train-OOF and validation decision."""

from __future__ import annotations

import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent


def main():
    path = PACKAGE / "artifacts/selection_summary.json"
    print("=== V11.8 typed multiguard + asymmetric-risk game ===")
    if not path.exists():
        print("Offline fit has not completed yet.")
        return
    value = json.loads(path.read_text())
    output = {
        "fixed_reference_cell": value["fixed_reference_cell"],
        "reward_note": value["reward_note"],
        "typed_gate": {
            "configuration": value["typed_gate"]["configuration"],
            "train_oof": value["typed_gate"]["train_oof"],
            "validation": value["typed_gate"]["validation"],
        },
        "a_router": {
            "configuration": value["a_router"]["configuration"],
            "train_oof": value["a_router"]["train_oof"],
            "validation": value["a_router"]["validation"],
        },
        "p_router": {"configuration": value["p_router"]["configuration"]},
        "train_oof_dynamic_minus_fixed": value["train_oof_dynamic_minus_fixed"],
        "train_oof_routing": value["train_oof_routing"],
        "validation_dynamic_minus_fixed": value["validation_dynamic_minus_fixed"],
        "validation_routing": value["validation_routing"],
        "train_ready": value["train_ready"],
        "validation_ready": value["validation_ready"],
        "ready_for_test_candidate": value["ready_for_test_candidate"],
    }
    print(json.dumps(output, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={value['ready_for_test_candidate']}")
    print("No test was run.")


if __name__ == "__main__":
    main()
