"""Print the compact five-stage causal audit."""

from __future__ import annotations

import json
from pathlib import Path


ARTIFACT = Path(__file__).resolve().parent / "artifacts" / "causal_audit.json"
METRICS = ("accuracy", "macro_f1", "evidence_precision", "evidence_recall", "evidence_f1", "fever_joint")


def _pct(value):
    return "--" if value is None else f"{100 * float(value):.2f}%"


def main():
    print("=== V8.3 causal audit (diagnostic only) ===")
    if not ARTIFACT.exists():
        print(f"Missing {ARTIFACT}")
        return
    summary = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    stages = summary["validation"]["stages"]
    print("\nValidation stage comparison:")
    print(f"{'stage':38s}" + "".join(f"{name:>12s}" for name in METRICS))
    for name, values in stages.items():
        if values is None:
            continue
        print(f"{name:38s}" + "".join(f"{_pct(values[key]):>12s}" for key in METRICS))
    print("\nClaim opportunity:")
    print(json.dumps(summary["validation"]["claim_opportunity"], indent=2))
    print("\nAction funnel:")
    print(json.dumps(summary["validation"]["action_funnel"], indent=2))
    print("\nCausal diagnosis:")
    print(json.dumps(summary["diagnosis"], indent=2))
    print("\nGold oracles are diagnostic upper bounds and are never deployable policies.")


if __name__ == "__main__":
    main()

