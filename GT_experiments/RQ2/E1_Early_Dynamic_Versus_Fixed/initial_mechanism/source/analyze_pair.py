"""Paired significance analysis for original A3 versus A3-GT-v4."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from game_theory_experiments_v2.analyze_pair import (
    load,
    pair_records,
    paired_bootstrap,
)
from game_theory_experiments_v2.metrics import (
    aggregate_game_metrics,
    class_balance_weights,
    compute_payoffs,
)

from .config import V4_PAYOFF_WEIGHTS


def rescore_v4_payoffs(records):
    """Make control/treatment utility summaries use identical V4 weights."""
    values = copy.deepcopy(records)
    weights = class_balance_weights(
        record["true_label"] for record in values
    )
    for record in values:
        record["payoffs"] = compute_payoffs(
            record,
            class_weight=weights[record["true_label"]],
            weights=V4_PAYOFF_WEIGHTS,
        )
    return values


def exact_mcnemar(pairs):
    import math

    a3_only = sum(
        a["pred_label"] == a["true_label"]
        and v4["pred_label"] != v4["true_label"]
        for a, v4 in pairs
    )
    v4_only = sum(
        a["pred_label"] != a["true_label"]
        and v4["pred_label"] == v4["true_label"]
        for a, v4 in pairs
    )
    n = a3_only + v4_only
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(n, value)
            for value in range(min(a3_only, v4_only) + 1)
        ) / (2**n)
        p_value = min(1.0, 2 * tail)
    return {
        "a3_only_correct": a3_only,
        "a3_gt_v4_only_correct": v4_only,
        "p_value": p_value,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a3", required=True)
    parser.add_argument("--a3-gt-v4", required=True, dest="a3_gt_v4")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    a3 = load(args.a3)
    v4 = load(args.a3_gt_v4)
    pairs = pair_records(a3, v4)
    a3_scored = rescore_v4_payoffs(a3)
    v4_scored = rescore_v4_payoffs(v4)
    result = {
        "n": len(pairs),
        "mcnemar": exact_mcnemar(pairs),
        "paired_bootstrap": {
            metric: paired_bootstrap(
                pairs, metric, args.bootstrap, args.seed
            )
            for metric in ("macro_f1", "accuracy", "evidence_f1", "fever")
        },
        "utility_weight_note": (
            "Both control and treatment game utilities are recomputed with "
            "the frozen V4 payoff weights."
        ),
        "a3_game_metrics": aggregate_game_metrics(a3_scored),
        "a3_gt_v4_game_metrics": aggregate_game_metrics(v4_scored),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
