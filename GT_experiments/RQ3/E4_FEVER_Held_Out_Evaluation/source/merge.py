from __future__ import annotations

import argparse
from pathlib import Path

from FEVER_in_domain_framework import SCHEMA_VERSION
from .config import A_ACTIONS, P_ACTIONS
from .io_utils import index_unique, load_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("p", "game", "a3"), required=True)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    rows = []
    for shard in range(args.num_shards):
        pattern = f"{args.split}_shard{shard:02d}-of-{args.num_shards:02d}.jsonl"
        path = input_dir / pattern
        if not path.exists():
            raise FileNotFoundError(path)
        rows.extend(load_jsonl(path))
    indexed = index_unique(rows, "rollout_id")
    for row in indexed.values():
        if row.get("schema_version") != SCHEMA_VERSION or row.get("split") != args.split:
            raise ValueError("schema/split mismatch")
    by_claim: dict[str, list[dict]] = {}
    for row in indexed.values():
        by_claim.setdefault(str(row["claim_key"]), []).append(row)
    expected_per_claim = {
        "p": len(P_ACTIONS),
        "game": len(P_ACTIONS) * len(A_ACTIONS),
        "a3": 1,
    }[args.kind]
    bad = {key: len(values) for key, values in by_claim.items() if len(values) != expected_per_claim}
    if bad:
        raise ValueError(f"incomplete claim cells: {list(bad.items())[:3]}")
    ordered = sorted(
        indexed.values(),
        key=lambda row: (
            int(row.get("clean_index", row.get("index", 0))),
            str(row.get("p_action", "")),
            str(row.get("a_action", "")),
        ),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(__import__("json").dumps(row, ensure_ascii=False) + "\n" for row in ordered), encoding="utf-8")
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION,
        "kind": args.kind,
        "split": args.split,
        "claims": len(by_claim),
        "cells": len(ordered),
        "cells_per_claim": expected_per_claim,
        "complete": True,
    })
    print(f"Merged {len(ordered)} rows -> {output}")


if __name__ == "__main__":
    main()
