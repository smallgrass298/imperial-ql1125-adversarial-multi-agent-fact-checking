"""Collect both Proposer actions for one FEVER split shard."""

from __future__ import annotations

import argparse
from pathlib import Path

from .model_runtime import load_model
from FEVER_in_domain_framework import SCHEMA_VERSION
from .config import BASE_SEED, DATA_DIR, MODEL_NAME, P_ACTIONS, P_DIR
from .io_utils import append_jsonl, load_jsonl, write_json
from .protocol import generate_proposer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    rows = [
        row for row in load_jsonl(args.input or DATA_DIR / f"{args.split}.jsonl")
        if int(row["index"]) % args.num_shards == args.shard_index
    ]
    output = Path(args.output or P_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    existing_rows = load_jsonl(output)
    existing = {str(row["rollout_id"]): row for row in existing_rows}
    expected = {
        f"fever:p:{args.split}:{row['claim_key']}:{action}"
        for row in rows for action in P_ACTIONS
    }
    if set(existing) - expected or len(existing) != len(existing_rows):
        raise ValueError("resume output has duplicate or unexpected rollout IDs")
    model = tokenizer = None
    if expected - set(existing):
        model, tokenizer = load_model(args.model)
    for position, row in enumerate(rows, 1):
        public = {key: value for key, value in row.items() if key != "offline_targets"}
        for action_index, action in enumerate(P_ACTIONS):
            rollout_id = f"fever:p:{args.split}:{row['claim_key']}:{action}"
            if rollout_id in existing:
                continue
            report = generate_proposer(
                model, tokenizer, public, action,
                BASE_SEED + int(row["index"]) * 101 + action_index * 17,
            )
            record = {
                "schema_version": SCHEMA_VERSION,
                "rollout_id": rollout_id,
                **public,
                "p_action": action,
                "proposer": report,
                "offline_targets": row["offline_targets"],
                "model": args.model,
            }
            append_jsonl(output, record)
            existing[rollout_id] = record
        print(f"claim {position}/{len(rows)} complete", flush=True)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION, "split": args.split,
        "claims": len(rows), "cells": len(existing),
        "complete": set(existing) == expected,
    })
    if set(existing) != expected:
        raise RuntimeError("incomplete Proposer shard")


if __name__ == "__main__":
    main()
