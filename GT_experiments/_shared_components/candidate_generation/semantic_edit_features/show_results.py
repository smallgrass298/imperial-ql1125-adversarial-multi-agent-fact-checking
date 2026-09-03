import json
from pathlib import Path

from .config import ARTIFACT_DIR


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    if not path.exists():
        print("V8.6 semantic edit selection is not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    print("=== V8.6 semantic counterfactual edit game ===")
    print(json.dumps(value["validation"], indent=2))
    print(f"\nTRAIN_OOF_SAFE_POLICY_EXISTS={value['train_oof_safe_policy_exists']}")
    print(f"READY_FOR_TEST_CANDIDATE={value['ready_for_test_candidate']}")
    print(value["stopping_rule"])


if __name__ == "__main__":
    main()
