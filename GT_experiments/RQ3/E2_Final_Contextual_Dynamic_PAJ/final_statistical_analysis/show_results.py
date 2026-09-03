"""Print the compact, paper-facing summary produced by the finalization package."""

from __future__ import annotations

import json

from .config import ARTIFACTS


def _load(name):
    path = ARTIFACTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _pct(value):
    return f"{100 * float(value):+.2f} pp"


def main():
    audit = _load("integrity_audit.json")
    statistics = _load("paired_statistics.json")
    robustness = _load("seed_robustness.json")
    if not audit or not statistics:
        print("Final paper artifacts are not available yet.")
        print("Run: bash game_theory_paper_finalization/submit_pipeline.sh")
        return
    print("=== Game-theory paper finalization ===")
    print(f"Integrity audit passed: {audit['passed']}")
    for comparison, value in statistics.items():
        if comparison == "scope_warning":
            continue
        print(f"\n{comparison} (paired validation claims):")
        for metric in ("accuracy", "macro_f1", "evidence_f1", "fever_joint"):
            record = value["metrics"][metric]
            lower, upper = record["bootstrap_95_ci"]
            print(
                f"  {metric:12s} {_pct(record['observed_delta'])}  "
                f"95% CI [{_pct(lower)}, {_pct(upper)}]  p={record['two_sided_bootstrap_p']:.4f}"
            )
    if robustness:
        aggregate = robustness["aggregate"]
        print("\nPredeclared grouped-OOF seed robustness:")
        print(f"  runs: {aggregate['runs']}")
        print(f"  validation-ready: {aggregate['validation_ready_count']}")
        print(f"  genuinely dynamic: {aggregate['genuinely_dynamic_count']}")
        print(f"  all-Accept: {aggregate['all_accept_count']}")
    print("\nPaper outputs:")
    print("  GAME_THEORY_FINAL_EVIDENCE_CN.md")
    print("  game_theory_paper_finalization/tables/")
    print("  game_theory_paper_finalization/figures/")


if __name__ == "__main__":
    main()
