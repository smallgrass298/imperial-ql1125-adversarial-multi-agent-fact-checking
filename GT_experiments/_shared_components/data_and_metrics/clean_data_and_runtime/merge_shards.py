"""Merge V6.1 shards and validate the complete empirical game."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .config import ADVERSARY_ACTIONS, PROPOSER_ACTIONS, ROLLOUT_DIR
from .runtime import append_jsonl, load_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = [ROLLOUT_DIR / f"{args.split}_shard{index:02d}-of-{args.num_shards:02d}.jsonl" for index in range(args.num_shards)]
    records = [row for path in paths for row in load_jsonl(path)]
    ids = [row["rollout_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate rollout ids across shards")
    by_claim = Counter((row["index"], row["p_action"], row["a_action"]) for row in records)
    if any(count != 1 for count in by_claim.values()):
        raise RuntimeError("Each claim/action cell must appear exactly once")
    claims = {row["index"] for row in records}
    expected = len(claims) * len(PROPOSER_ACTIONS) * len(ADVERSARY_ACTIONS)
    if len(records) != expected:
        raise RuntimeError(f"Incomplete merged game: {len(records)}/{expected}")
    output = Path(args.output or (ROLLOUT_DIR / f"{args.split}_game.jsonl"))
    if output.exists():
        output.unlink()
    for row in sorted(records, key=lambda value: (int(value["index"]), value["p_action"], value["a_action"])):
        append_jsonl(output, row)
    write_json(output.with_suffix(".manifest.json"), {
        "split": args.split,
        "claims": len(claims),
        "rollouts": len(records),
        "complete_factorial": True,
        "source_shards": [str(path) for path in paths],
    })
    print(f"Merged {len(records)} rollouts for {len(claims)} claims -> {output}")


if __name__ == "__main__":
    main()
