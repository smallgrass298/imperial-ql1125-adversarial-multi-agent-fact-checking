"""Gold-only diagnostic: does the existing 2x2 action space permit dynamics?"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v4.runtime import load_jsonl, write_json

from .config import ARTIFACT_DIR, CELL_ACTIONS, SOURCE


def action_key(row):
    return f"{row['p_action']}|{row['a_action']}"


def grouped(rows):
    output = defaultdict(dict)
    for row in rows:
        output[int(row["index"])][action_key(row)] = row
    for index, cells in output.items():
        if set(cells) != set(CELL_ACTIONS):
            raise RuntimeError(f"Claim {index} is missing a 2x2 cell")
    return dict(output)


def _value(row, mode):
    if mode == "full_joint":
        return float(row["payoffs"]["joint_utility"])
    return 0.5 * (
        float(row["payoffs"]["p_local"])
        + float(row["payoffs"]["a_local"])
    )


def oracle_summary(rows, mode):
    game = grouped(rows)
    means = {
        action: sum(_value(cells[action], mode) for cells in game.values()) / len(game)
        for action in CELL_ACTIONS
    }
    fixed = max(sorted(CELL_ACTIONS), key=lambda action: means[action])
    winners = Counter()
    oracle_total = 0.0
    fixed_total = 0.0
    positive_gain_claims = 0
    for cells in game.values():
        values = {action: _value(row, mode) for action, row in cells.items()}
        winner = max(sorted(values), key=lambda action: values[action])
        winners[winner] += 1
        oracle_total += values[winner]
        fixed_total += values[fixed]
        positive_gain_claims += values[winner] > values[fixed] + 1.0e-12
    oracle_mean = oracle_total / len(game)
    fixed_mean = fixed_total / len(game)
    return {
        "claims": len(game),
        "value_mode": mode,
        "best_fixed_cell": fixed,
        "mean_by_cell": means,
        "per_claim_oracle_best_counts": dict(winners),
        "claims_with_positive_oracle_gain_over_fixed": positive_gain_claims,
        "positive_oracle_gain_rate": positive_gain_claims / len(game),
        "best_fixed_mean": fixed_mean,
        "per_claim_oracle_mean": oracle_mean,
        "oracle_gain_over_fixed": oracle_mean - fixed_mean,
        "diagnostic_only_gold_not_deployable": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--output", default=str(ARTIFACT_DIR / "oracle_action_space.json"))
    args = parser.parse_args()
    source = Path(args.source)
    output = {}
    for split in ("train", "valid"):
        rows = load_jsonl(source / f"{split}_game.jsonl")
        output[split] = {
            mode: oracle_summary(rows, mode)
            for mode in ("role_local", "full_joint")
        }
    write_json(args.output, output)
    print(output)


if __name__ == "__main__":
    main()

