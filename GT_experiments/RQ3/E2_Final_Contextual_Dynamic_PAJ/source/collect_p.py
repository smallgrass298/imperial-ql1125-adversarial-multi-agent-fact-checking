from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v13_bonded_paj.data import offline_targets, prepare_clean_splits, public_view

from . import SCHEMA_VERSION
from .config import BASE_SEED, P_ACTIONS, P_CACHE_DIR
from .io_utils import append_jsonl, index_unique, load_jsonl, write_json
from .protocol import generate_proposer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--model", default=common.MODEL_NAME)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    clean, audit = prepare_clean_splits()
    source_rows = [row for row in clean[args.split] if int(row["clean_index"]) % args.num_shards == args.shard_index]
    if args.max_samples is not None:
        source_rows = source_rows[: args.max_samples]
    output = Path(args.output or P_CACHE_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    expected = {
        f"v15:p:{args.split}:{row['claim_key']}:{action}"
        for row in source_rows for action in P_ACTIONS
    }
    existing = index_unique(load_jsonl(output), "rollout_id") if output.exists() else {}
    unexpected = set(existing) - expected
    if unexpected:
        raise ValueError(f"resume output contains unexpected IDs: {sorted(unexpected)[:3]}")
    for identifier, record in existing.items():
        if record.get("schema_version") != SCHEMA_VERSION or record.get("split") != args.split:
            raise ValueError(f"resume metadata mismatch for {identifier}")
    pending = expected - set(existing)
    print(
        f"V15 P {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(source_rows)} cells={len(expected)} completed={len(existing)}",
        flush=True,
    )
    model = tokenizer = None
    if pending:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing CPU model fallback")
        model, tokenizer = common.load_model(args.model)
    created, started = 0, time.time()
    for position, raw_row in enumerate(source_rows, 1):
        row = public_view(raw_row)
        for action_index, action in enumerate(P_ACTIONS):
            rollout_id = f"v15:p:{args.split}:{row['claim_key']}:{action}"
            if rollout_id not in pending:
                continue
            report = generate_proposer(
                model,
                tokenizer,
                row,
                action,
                BASE_SEED + int(row["clean_index"]) * 101 + action_index * 17,
            )
            record = {
                "schema_version": SCHEMA_VERSION,
                "rollout_id": rollout_id,
                **row,
                "p_action": action,
                "proposer": report,
                "offline_targets": offline_targets(raw_row),
                "model": args.model,
                "information_policy": {
                    "generation_sees_gold": False,
                    "p_sees_claim_and_complete_nonleaking_evidence": True,
                    "gold_attached_after_generation": True,
                },
            }
            append_jsonl(output, record)
            existing[rollout_id] = record
            pending.remove(rollout_id)
            created += 1
        print(f"claim {position}/{len(source_rows)} complete", flush=True)
        if created and created % 10 == 0:
            print(f"created={created} elapsed={(time.time()-started)/3600:.2f}h", flush=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "proposer_counterfactuals",
        "split": args.split,
        "claims": len(source_rows),
        "expected_cells": len(expected),
        "observed_cells": len(existing),
        "complete": set(existing) == expected,
        "data_audit": audit,
    }
    write_json(output.with_suffix(".manifest.json"), manifest)
    if pending:
        raise RuntimeError(f"missing {len(pending)} P cells")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

