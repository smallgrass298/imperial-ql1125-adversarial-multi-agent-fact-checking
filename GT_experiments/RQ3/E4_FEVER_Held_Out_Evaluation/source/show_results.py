"""Print the completed FEVER in-domain validation and optional test result."""

from __future__ import annotations

import json
from pathlib import Path

from .config import ARTIFACT_DIR


def pct(value):
    return f"{100 * float(value):.2f}%"


def row(name, metrics):
    return (
        f"{name:<18} {pct(metrics['accuracy']):>8} {pct(metrics['macro_f1']):>10} "
        f"{pct(metrics['evidence_f1']):>9} {pct(metrics['fever_joint']):>9}"
    )


def display(title, value):
    print(f"\n{title}")
    print(f"{'Method':<18} {'Acc':>8} {'Macro-F1':>10} {'Ev-F1':>9} {'FEVER':>9}")
    print("-" * 68)
    print(row("Same-P", value["same_p"]))
    print(row("Fixed", value["fixed"]))
    print(row("Dynamic PAJ", value["dynamic"]))


def main():
    selection_path = ARTIFACT_DIR / "selection_summary.json"
    if not selection_path.exists():
        raise SystemExit("No completed validation result. Run submit_train_valid.sh first.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    print("=== FEVER in-domain P-A-J framework ===")
    print("Policy fitted on FEVER train; no PolitiHop policy weights are reused.")
    display("FEVER paper-dev validation", selection["validation"])
    print(row("Oracle", selection["validation_oracle"]))
    print("\nFrozen configuration:")
    print(json.dumps({
        "fixed_pair": selection["fixed_reference"]["pair"],
        **selection["selected_margins"],
        "paper_test_allowed": selection["readiness"]["frozen_test_allowed"],
    }, indent=2))
    test_path = ARTIFACT_DIR / "test_summary.json"
    if test_path.exists():
        test = json.loads(test_path.read_text(encoding="utf-8"))
        display("FEVER paper-test", test["test"])
        print(row("Oracle", test["oracle"]))
        print("Policy refit on paper-test: no")
    else:
        print("\nPaper-test has not been run.")


if __name__ == "__main__":
    main()
