"""Exit successfully only when the frozen validation gate permits paper-test."""

import json

from .config import ARTIFACT_DIR


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    if not path.exists():
        raise SystemExit("Run and inspect train/validation before paper-test.")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not summary["readiness"].get("frozen_test_allowed"):
        raise SystemExit("Validation gate is not satisfied; paper-test was not submitted.")
    print("Frozen validation gate passed. No parameters will be fitted on paper-test.")


if __name__ == "__main__":
    main()
