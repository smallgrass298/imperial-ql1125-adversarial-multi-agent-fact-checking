"""Print V11.7 collection quality and both train/validation-only fits."""

from __future__ import annotations

import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def compact_router(value):
    if not value:
        return None
    return {
        "fixed_reference_cell": value.get("fixed_reference_cell"),
        "train_oof_dynamic_minus_fixed": value.get("train_oof_dynamic_minus_fixed"),
        "train_oof_routing": value.get("train_oof_routing"),
        "validation_dynamic_minus_fixed": value.get("validation_dynamic_minus_fixed"),
        "validation_routing": value.get("validation_routing"),
        "ready_for_test_candidate": value.get("ready_for_test_candidate"),
    }


def compact_selective(value):
    if not value:
        return None
    return {
        "fixed_reference_cell": value.get("fixed_reference_cell"),
        "correction_gate": value.get("correction_gate"),
        "a_router": value.get("a_router"),
        "p_router": value.get("p_router"),
        "train_oof_dynamic_minus_fixed": value.get("train_oof_dynamic_minus_fixed"),
        "validation_dynamic_minus_fixed": value.get("validation_dynamic_minus_fixed"),
        "ready_for_test_candidate": value.get("ready_for_test_candidate"),
    }


def main():
    train = read(PACKAGE / "rollouts/train_game.manifest.json")
    valid = read(PACKAGE / "rollouts/valid_game.manifest.json")
    gate = read(PACKAGE / "artifacts/baseline_gate/correction_gate_summary.json")
    router = read(PACKAGE / "artifacts/baseline_router/selection_summary.json")
    selective = read(PACKAGE / "artifacts/selective/selection_summary.json")
    print("=== V11.7 functionally typed conditional adversary ===")
    if not train or not valid:
        print("Collection/merge is not complete yet.")
        return
    print("\nProtocol manifests:")
    print(json.dumps({"train": train, "validation": valid}, indent=2))
    print("\nReference calibrated correction gate:")
    print(json.dumps(gate or "not available yet", indent=2))
    print("\nReference sequential Router:")
    print(json.dumps(compact_router(router) or "not available yet", indent=2))
    print("\nSelective robustness fit:")
    print(json.dumps(compact_selective(selective) or "not available yet", indent=2))
    ready = bool(
        router and selective
        and router.get("ready_for_test_candidate")
        and selective.get("ready_for_test_candidate")
    )
    print(f"\nREADY_FOR_TEST_CANDIDATE={ready}")
    print("No test was run. A test is allowed only after protocol and both validation gates pass.")


if __name__ == "__main__":
    main()
