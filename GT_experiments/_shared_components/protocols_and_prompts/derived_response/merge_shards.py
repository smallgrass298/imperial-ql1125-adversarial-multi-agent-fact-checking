"""Merge and verify the complete V11.6.2 conditional 2-by-2 game."""

from __future__ import annotations

import argparse
from collections import Counter

from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json

from .config import A_ACTIONS, P_ACTIONS, ROLLOUT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    paths = [
        ROLLOUT_DIR / f"{args.split}_shard{i:02d}-of-{args.num_shards:02d}.jsonl"
        for i in range(args.num_shards)
    ]
    rows = [row for path in paths for row in load_jsonl(path)]
    ids = [row["rollout_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate V11.6.2 rollout IDs")
    counts = Counter(
        (int(row["index"]), row["p_action"], row["a_action"]) for row in rows
    )
    claims = {int(row["index"]) for row in rows}
    expected = len(claims) * len(P_ACTIONS) * len(A_ACTIONS)
    if len(rows) != expected or any(value != 1 for value in counts.values()):
        raise RuntimeError(f"Incomplete V11.6.2 game {len(rows)}/{expected}")
    output = ROLLOUT_DIR / f"{args.split}_game.jsonl"
    if output.exists():
        output.unlink()
    for row in sorted(rows, key=lambda value: (
        int(value["index"]), value["p_action"], value["a_action"],
    )):
        append_jsonl(output, row)
    strategy = Counter(
        (row["a_action"], row["adversary"].get("response", "INVALID")) for row in rows
    )
    failure_reasons = Counter(
        reason
        for row in rows
        for reason in row["adversary"].get("protocol_failure_reasons", [])
    )
    warning_reasons = Counter(
        reason
        for row in rows
        for reason in row["adversary"].get("protocol_warnings", [])
    )
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": "11.6.2-derived-response-adversary",
        "split": args.split,
        "claims": len(claims),
        "cells": len(rows),
        "complete_factorial": True,
        "a_conditioned_on_p": True,
        "a_response_derived_from_label_relation": True,
        "a_strategy_response_counts": {
            f"{action}|{response}": count
            for (action, response), count in sorted(strategy.items())
        },
        "protocol_retry_cells": sum(bool(row["adversary"].get("retry_called")) for row in rows),
        "protocol_safe_fallback_cells": sum(bool(row["adversary"].get("protocol_fallback")) for row in rows),
        "protocol_failure_reasons_after_retry": dict(failure_reasons),
        "protocol_warning_counts": dict(warning_reasons),
        "label_disagreements": sum(
            row["proposer"].get("label") != row["adversary"].get("label")
            for row in rows if row["adversary"].get("parsed_ok")
        ),
        "order_balanced_arbiter_calls": sum(
            len(row.get("arbitration_passes", [])) for row in rows
        ),
        "test_not_used": True,
    })
    print(f"Merged {len(rows)} cells for {len(claims)} claims -> {output}")


if __name__ == "__main__":
    main()
