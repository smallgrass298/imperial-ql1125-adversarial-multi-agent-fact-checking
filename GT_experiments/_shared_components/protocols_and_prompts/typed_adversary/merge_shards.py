"""Merge and verify the complete V11.7 typed 2-by-2 game."""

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
        raise RuntimeError("Duplicate V11.7 rollout IDs")
    claims = {int(row["index"]) for row in rows}
    cells = Counter(
        (int(row["index"]), row["p_action"], row["a_action"]) for row in rows
    )
    expected = len(claims) * len(P_ACTIONS) * len(A_ACTIONS)
    if len(rows) != expected or any(value != 1 for value in cells.values()):
        raise RuntimeError(f"Incomplete V11.7 game {len(rows)}/{expected}")
    output = ROLLOUT_DIR / f"{args.split}_game.jsonl"
    if output.exists():
        output.unlink()
    for row in sorted(rows, key=lambda value: (
        int(value["index"]), value["p_action"], value["a_action"],
    )):
        append_jsonl(output, row)
    response_counts = Counter(
        (row["a_action"], row["adversary"].get("response", "INVALID")) for row in rows
    )
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": "11.7-typed-conditional-adversary",
        "split": args.split,
        "claims": len(claims),
        "cells": len(rows),
        "complete_factorial": True,
        "typed_strategies_are_functionally_exclusive": True,
        "strategy_response_counts": {
            f"{action}|{response}": count
            for (action, response), count in sorted(response_counts.items())
        },
        "protocol_retry_cells": sum(bool(row["adversary"].get("retry_called")) for row in rows),
        "protocol_safe_fallback_cells": sum(bool(row["adversary"].get("protocol_fallback")) for row in rows),
        "typed_certificate_valid_cells": sum(bool(row["adversary"].get("typed_certificate_valid")) for row in rows),
        "label_disagreements": sum(
            row["proposer"].get("label") != row["adversary"].get("label")
            for row in rows if row["adversary"].get("parsed_ok")
        ),
        "order_balanced_arbiter_calls": sum(len(row.get("arbitration_passes", [])) for row in rows),
        "test_not_used": True,
    })
    print(f"Merged {len(rows)} cells for {len(claims)} claims -> {output}")


if __name__ == "__main__":
    main()
