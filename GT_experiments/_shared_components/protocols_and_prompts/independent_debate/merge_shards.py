"""Merge and verify complete V11 shards."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json

from .config import A_ACTIONS, P_ACTIONS, ROLLOUT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    paths = [
        ROLLOUT_DIR / f"{args.split}_shard{index:02d}-of-{args.num_shards:02d}.jsonl"
        for index in range(args.num_shards)
    ]
    rows = [row for path in paths for row in load_jsonl(path)]
    identities = [row["rollout_id"] for row in rows]
    if len(identities) != len(set(identities)):
        raise RuntimeError("Duplicate rollout IDs")
    counts = Counter((int(row["index"]), row["p_action"], row["a_action"]) for row in rows)
    if any(value != 1 for value in counts.values()):
        raise RuntimeError("Duplicate game cells")
    claims = {int(row["index"]) for row in rows}
    expected = len(claims) * len(P_ACTIONS) * len(A_ACTIONS)
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete V11 merged game {len(rows)}/{expected}")
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_game.jsonl")
    if output.exists():
        output.unlink()
    for row in sorted(rows, key=lambda item: (int(item["index"]), item["p_action"], item["a_action"])):
        append_jsonl(output, row)
    write_json(output.with_suffix(".manifest.json"), {
        "split": args.split, "claims": len(claims), "rollouts": len(rows),
        "complete_factorial": True, "source_shards": [str(path) for path in paths],
    })
    print(f"Merged {len(rows)} cells for {len(claims)} claims -> {output}")


if __name__ == "__main__":
    main()
