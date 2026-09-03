"""Show V11.6 conditional-A behaviour and sequential Router results."""

from __future__ import annotations

import json

from .config import ARTIFACT_DIR, ROUTER_ARTIFACT_DIR


def main():
    gate_path = ARTIFACT_DIR / "correction_gate_summary.json"
    router_path = ROUTER_ARTIFACT_DIR / "selection_summary.json"
    print("=== V11.6 P-conditioned adversarial game ===\n")
    if not gate_path.exists():
        print("Conditional-A collection/gating is not available yet.")
        return
    gate = json.loads(gate_path.read_text())
    print("Conditional-A behaviour after the grouped correction gate:")
    for split in ("train_oof", "validation"):
        values = gate[split]
        print(f"\n{split}:")
        print(json.dumps({
            "cells": values.get("cells"),
            "confirmations": values.get("confirmations"),
            "corrections": values.get("corrections"),
            "protocol_invalid": values.get("protocol_invalid"),
            "a_response_changes_with_p_rate": values.get("a_response_changes_with_p_rate"),
            "a_strategies_produce_different_reports_rate": values.get("a_strategies_produce_different_reports_rate"),
            "potentially_beneficial": values.get("potentially_beneficial"),
            "potentially_harmful": values.get("potentially_harmful"),
            "gate_winner_a": values.get("gate_winner_a"),
            "realised_beneficial": values.get("realised_beneficial"),
            "realised_harmful": values.get("realised_harmful"),
            "accepted_correction_precision": values.get("accepted_correction_precision"),
            "correction_gate_safe": values.get("correction_gate_safe"),
            "by_a_action": values.get("by_a_action"),
        }, indent=2))
    if not router_path.exists():
        print("\nSequential Router is not available yet.")
        return
    summary = json.loads(router_path.read_text())
    margins = summary["train_oof_margin_selection"]
    print("\nSequential Router:")
    print(f"Fixed reference: {summary['fixed_reference_cell']}")
    print(
        f"Train-selected margins: P={margins['selected_p_margin']}, "
        f"A={margins['selected_a_margin']}"
    )
    print("\nTrain OOF Dynamic minus Fixed:")
    print(json.dumps(summary["train_oof_dynamic_minus_fixed"], indent=2))
    print("\nTrain OOF routing:")
    print(json.dumps(summary["train_oof_routing"], indent=2))
    print("\nValidation Dynamic minus Fixed:")
    print(json.dumps(summary["validation_dynamic_minus_fixed"], indent=2))
    print("\nValidation routing:")
    print(json.dumps(summary["validation_routing"], indent=2))
    print("\nTrain checks:")
    print(json.dumps(summary["train_oof_checks"], indent=2))
    print("\nValidation checks:")
    print(json.dumps(summary["validation_checks"], indent=2))
    print(f"\nREADY_FOR_TEST_CANDIDATE={summary['ready_for_test_candidate']}")
    print("No test job is included.")


if __name__ == "__main__":
    main()

