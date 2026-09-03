"""Show protocol salvage, calibrated gate, and Router results."""

from __future__ import annotations

import json

from .config import ARTIFACT_DIR, ROUTER_ARTIFACT_DIR


def main():
    repair_path = ARTIFACT_DIR / "protocol_repair_summary.json"
    gate_path = ARTIFACT_DIR / "correction_gate_summary.json"
    router_path = ROUTER_ARTIFACT_DIR / "selection_summary.json"
    print("=== V11.6.1 protocol repair + calibrated gate ===\n")
    if not repair_path.exists():
        print("Protocol repair is not available yet.")
        return
    repair = json.loads(repair_path.read_text())
    print("Protocol repair:")
    print(json.dumps({
        "train": repair["train"],
        "validation": repair["validation"],
    }, indent=2))
    if not gate_path.exists():
        print("\nCalibrated correction gate is not available yet.")
        return
    gate = json.loads(gate_path.read_text())
    print("\nCalibrated correction gate:")
    print(json.dumps({
        "selected_margin": gate["selected_margin"],
        "train_oof": gate["train_oof"],
        "validation": gate["validation"],
    }, indent=2))
    if not router_path.exists():
        print("\nSequential Router is not available yet.")
        return
    router = json.loads(router_path.read_text())
    margins = router["train_oof_margin_selection"]
    print("\nSequential Router:")
    print(json.dumps({
        "fixed_reference_cell": router["fixed_reference_cell"],
        "selected_p_margin": margins["selected_p_margin"],
        "selected_a_margin": margins["selected_a_margin"],
        "train_oof_dynamic_minus_fixed": router["train_oof_dynamic_minus_fixed"],
        "train_oof_routing": router["train_oof_routing"],
        "validation_dynamic_minus_fixed": router["validation_dynamic_minus_fixed"],
        "validation_routing": router["validation_routing"],
        "train_oof_checks": router["train_oof_checks"],
        "validation_checks": router["validation_checks"],
        "ready_for_test_candidate": router["ready_for_test_candidate"],
    }, indent=2))
    print("\nNo test job is included.")


if __name__ == "__main__":
    main()

