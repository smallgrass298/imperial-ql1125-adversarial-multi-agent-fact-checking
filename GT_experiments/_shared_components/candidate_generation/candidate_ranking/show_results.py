from __future__ import annotations

import json
from pathlib import Path


PATH = Path(__file__).resolve().parent / "artifacts" / "candidate_ranker_summary.json"


def main():
    print("=== V8.4 candidate-ranker feasibility ===")
    if not PATH.exists():
        print(f"Missing {PATH}")
        return
    summary = json.loads(PATH.read_text(encoding="utf-8"))
    print(json.dumps(summary["validation"], indent=2))
    print(f"\nREADY_TO_USE_AS_A_CANDIDATE_GENERATOR={summary['ready_to_use_as_A_candidate_generator']}")
    print(summary["next_step_rule"])


if __name__ == "__main__":
    main()

