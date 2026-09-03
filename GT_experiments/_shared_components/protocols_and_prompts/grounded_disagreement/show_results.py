"""Print the staged V11.3 diagnostics and safety decision."""

import json

from .config import ARTIFACT_DIR


def _show(title, path):
    print(f"\n{title}:")
    if not path.exists():
        print("not available yet")
        return None
    value = json.loads(path.read_text())
    print(json.dumps(value, indent=2))
    return value


def main():
    print("=== V11.3 evidence-grounded disagreement game ===")
    _show("Pre-run 2x2 oracle action-space diagnostic", ARTIFACT_DIR / "oracle_action_space.json")
    _show("Grouped-OOF correction gate", ARTIFACT_DIR / "correction_gate_summary.json")
    selection = _show("Conservative contextual QRE", ARTIFACT_DIR / "selection_summary.json")
    if selection is None:
        print("\nPipeline is not complete. No test job exists.")
        return
    print(f"\nREADY_FOR_TEST_CANDIDATE={selection['ready_for_test_candidate']}")
    print("No test job is included. Review train OOF and validation first.")


if __name__ == "__main__":
    main()

