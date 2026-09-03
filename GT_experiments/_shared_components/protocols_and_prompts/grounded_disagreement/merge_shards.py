"""Merge and verify the complete V11.3 2x2 game."""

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
        raise RuntimeError("Duplicate V11.3 rollout IDs")
    counts = Counter((int(r["index"]), r["p_action"], r["a_action"]) for r in rows)
    claims = {int(row["index"]) for row in rows}
    expected = len(claims) * len(P_ACTIONS) * len(A_ACTIONS)
    if len(rows) != expected or any(value != 1 for value in counts.values()):
        raise RuntimeError(f"Incomplete V11.3 game {len(rows)}/{expected}")
    output = ROLLOUT_DIR / f"{args.split}_game.jsonl"
    if output.exists():
        output.unlink()
    for row in sorted(rows, key=lambda r: (int(r["index"]), r["p_action"], r["a_action"])):
        append_jsonl(output, row)
    write_json(output.with_suffix(".manifest.json"), {
        "split": args.split, "claims": len(claims), "cells": len(rows),
        "complete_factorial": True,
        "disagreements": sum(
            row["proposer"].get("label") != row["adversary"].get("label")
            for row in rows
        ),
        "order_balanced_arbiter_calls": sum(
            len(row.get("arbitration_passes", [])) for row in rows
        ),
    })
    print(f"Merged {len(rows)} cells for {len(claims)} claims -> {output}")


if __name__ == "__main__":
    main()

