"""Print training, strategy-selection, and final V4 results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ARTIFACT_DIR, RESULTS_DIR


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training",
        default=str(ARTIFACT_DIR / "training_summary.json"),
    )
    parser.add_argument(
        "--summary",
        default=str(
            RESULTS_DIR / "v4finaltest_test_summary_A3-GT-v4.json"
        ),
    )
    parser.add_argument("--paired", default="")
    args = parser.parse_args()

    training = load(args.training)
    summary = load(args.summary)
    print("\nLINEAR JUDGE")
    print(
        json.dumps(
            training["linear_judge"], indent=2, ensure_ascii=False
        )
    )
    game = training["empirical_game"]
    print("\nEMPIRICAL RESTRICTED GAME")
    print("Pure Nash:", game["pure_nash_equilibria"])
    print("System-welfare optimum:", game["system_welfare_optimum"])

    print("\nDYNAMIC TEST PERFORMANCE")
    task = summary["task_metrics"]
    for key in (
        "accuracy",
        "macro_f1",
        "evidence_precision",
        "evidence_recall",
        "evidence_f1",
        "fever_joint",
    ):
        print(f"{key:<24}{task[key]:.4f}")
    print("\nSTRATEGY SELECTION")
    print(
        json.dumps(
            summary["selection_metrics"], indent=2, ensure_ascii=False
        )
    )
    if args.paired:
        paired = load(args.paired)
        print("\nPAIRED A3 COMPARISON")
        print(json.dumps(paired, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
