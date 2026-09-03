from __future__ import annotations

import json

from .config import ARTIFACT_DIR


def main():
    path = ARTIFACT_DIR / "model_heterogeneity_summary.json"
    print("=== V15 paired different-model A control ===")
    if not path.exists():
        print("Results are not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({
        "models": value["models"],
        "claims": value["claims"],
        "paired_output_diversity": value["paired_output_diversity"],
        "candidate_opportunity": value["candidate_opportunity"],
    }, indent=2))
    print("\nDiagnostic only: complementary candidates are not yet a deployable policy gain.")


if __name__ == "__main__":
    main()

