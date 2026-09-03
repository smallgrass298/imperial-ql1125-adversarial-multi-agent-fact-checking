from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def main():
    print("=== V8.5.1 post-audit selector ===")
    path = ARTIFACT_DIR / "selection_summary.json"
    if not path.exists():
        print(f"Missing {path}")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    for title, key in (
        ("Split audit", "split_audit"),
        ("Post-selector diagnostic", "post_selector_diagnostic_validation"),
        ("Actually deployed validation", "deployed_validation"),
        ("Same P-only", "same_P_only_validation"),
        ("Previous pre-output Router", "pre_output_router_validation"),
        ("Generated-candidate oracle", "generated_candidate_oracle_validation"),
        ("Train OOF selection", "train_oof_selected"),
    ):
        print(f"\n{title}:")
        print(json.dumps(value[key], indent=2))
    print(f"\nTRAIN_OOF_SAFE_POLICY_EXISTS={value['train_oof_safe_policy_exists']}")
    print(f"READY_FOR_TEST_CANDIDATE={value['ready_for_test_candidate']}")
    print("No test implementation or test job is included.")


if __name__ == "__main__":
    main()

