"""Paired statistical analysis for A3 and A3-GT-v2 record files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .metrics import aggregate_game_metrics


def load(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pair_records(left_records, right_records):
    left = {(record["article_id"], record["index"]): record for record in left_records}
    right = {
        (record["article_id"], record["index"]): record for record in right_records
    }
    keys = sorted(left.keys() & right.keys())
    if len(keys) != len(left) or len(keys) != len(right):
        raise ValueError(
            f"Record mismatch: A3={len(left)}, A3-GT-v2={len(right)}, "
            f"paired={len(keys)}"
        )
    return [(left[key], right[key]) for key in keys]


def exact_mcnemar(pairs):
    a3_only = sum(
        (a3["pred_label"] == a3["true_label"])
        and (v2["pred_label"] != v2["true_label"])
        for a3, v2 in pairs
    )
    v2_only = sum(
        (a3["pred_label"] != a3["true_label"])
        and (v2["pred_label"] == v2["true_label"])
        for a3, v2 in pairs
    )
    n = a3_only + v2_only
    if n == 0:
        p_value = 1.0
    else:
        tail = (
            sum(math.comb(n, k) for k in range(min(a3_only, v2_only) + 1))
            / (2**n)
        )
        p_value = min(1.0, 2 * tail)
    return {
        "a3_only_correct": a3_only,
        "a3_gt_v2_only_correct": v2_only,
        "p_value": p_value,
    }


def metric_value(records, metric):
    if metric == "macro_f1":
        scores = []
        for label in (0, 1, 2):
            tp = sum(
                record["true_label"] == label
                and record["pred_label"] == label
                for record in records
            )
            fp = sum(
                record["true_label"] != label
                and record["pred_label"] == label
                for record in records
            )
            fn = sum(
                record["true_label"] == label
                and record["pred_label"] != label
                for record in records
            )
            denominator = 2 * tp + fp + fn
            scores.append(2 * tp / denominator if denominator else 0.0)
        return float(np.mean(scores))
    if metric == "accuracy":
        return float(
            np.mean(
                [
                    record["pred_label"] == record["true_label"]
                    for record in records
                ]
            )
        )
    if metric == "evidence_f1":
        return float(np.nanmean([record["ev_f1"] for record in records]))
    if metric == "fever":
        return float(np.mean([bool(record["fever_ok"]) for record in records]))
    raise KeyError(metric)


def paired_bootstrap(pairs, metric, iterations=5000, seed=0):
    rng = np.random.default_rng(seed)
    left = [a3 for a3, _ in pairs]
    right = [v2 for _, v2 in pairs]
    observed = metric_value(right, metric) - metric_value(left, metric)
    deltas = []
    n = len(pairs)
    for _ in range(iterations):
        indices = rng.integers(0, n, size=n)
        sample_left = [left[index] for index in indices]
        sample_right = [right[index] for index in indices]
        deltas.append(
            metric_value(sample_right, metric)
            - metric_value(sample_left, metric)
        )
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "observed_delta": observed,
        "ci95": [float(low), float(high)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a3", required=True)
    parser.add_argument("--a3-gt-v2", required=True, dest="a3_gt_v2")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    a3 = load(args.a3)
    v2 = load(args.a3_gt_v2)
    pairs = pair_records(a3, v2)
    result = {
        "n": len(pairs),
        "mcnemar": exact_mcnemar(pairs),
        "paired_bootstrap": {
            metric: paired_bootstrap(pairs, metric, args.bootstrap, args.seed)
            for metric in ("macro_f1", "accuracy", "evidence_f1", "fever")
        },
        "a3_game_metrics": aggregate_game_metrics(a3),
        "a3_gt_v2_game_metrics": aggregate_game_metrics(v2),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
