"""Merge and verify V7 complete-game shards."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .config import ADVERSARY_ACTIONS, PROPOSER_ACTIONS, ROLLOUT_DIR
from .runtime import append_jsonl, load_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    paths = [ROLLOUT_DIR / f"{args.split}_shard{i:02d}-of-{args.num_shards:02d}.jsonl" for i in range(args.num_shards)]
    rows = [row for path in paths for row in load_jsonl(path)]
    ids = [row["rollout_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate rollout ids")
    counts = Counter((row["index"], row["p_action"], row["a_action"]) for row in rows)
    if any(value != 1 for value in counts.values()):
        raise RuntimeError("Duplicate action cells")
    claims = {int(row["index"]) for row in rows}
    expected = len(claims) * len(PROPOSER_ACTIONS) * len(ADVERSARY_ACTIONS)
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete merged V7 game: {len(rows)}/{expected}")
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_game.jsonl")
    if output.exists():
        output.unlink()
    for row in sorted(rows, key=lambda x: (int(x["index"]), x["p_action"], x["a_action"])):
        append_jsonl(output, row)
    write_json(output.with_suffix(".manifest.json"), {
        "split": args.split, "claims": len(claims), "rollouts": len(rows),
        "complete_factorial": True, "source_shards": [str(path) for path in paths],
    })
    print(f"Merged {len(rows)} V7 rollouts for {len(claims)} claims -> {output}")


if __name__ == "__main__":
    main()

