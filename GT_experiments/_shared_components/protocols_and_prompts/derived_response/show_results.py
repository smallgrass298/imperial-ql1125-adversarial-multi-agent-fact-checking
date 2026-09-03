"""Show collection quality, gate safety, and sequential Router results."""

from __future__ import annotations

import json

from .config import ARTIFACT_DIR, ROLLOUT_DIR, ROUTER_ARTIFACT_DIR


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    print("=== V11.6.2 derived-response conditional adversary ===\n")
    train_manifest = read(ROLLOUT_DIR / "train_game.manifest.json")
    valid_manifest = read(ROLLOUT_DIR / "valid_game.manifest.json")
    if not train_manifest or not valid_manifest:
        print("Full train/validation collection and merge are not available yet.")
        return
    print("Collection protocol quality:")
    print(json.dumps({
        "train": train_manifest,
        "validation": valid_manifest,
    }, indent=2))
    gate = read(ARTIFACT_DIR / "correction_gate_summary.json")
    if not gate:
        print("\nCalibrated correction gate is not available yet.")
        return
    print("\nCalibrated correction gate:")
    print(json.dumps({
        "selected_margin": gate["selected_margin"],
        "train_oof": gate["train_oof"],
        "validation": gate["validation"],
    }, indent=2))
    router = read(ROUTER_ARTIFACT_DIR / "selection_summary.json")
    if not router:
        print("\nSequential Router is not available yet.")
        return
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
