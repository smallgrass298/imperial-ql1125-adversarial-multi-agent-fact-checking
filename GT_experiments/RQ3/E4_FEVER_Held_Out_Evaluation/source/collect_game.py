"""Collect the complete two-by-three FEVER PAJ action matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

from .model_runtime import load_model
from FEVER_in_domain_framework import SCHEMA_VERSION
from .config import A_ACTIONS, BASE_SEED, MODEL_NAME, P_ACTIONS, P_DIR, ROLLOUT_DIR
from .io_utils import append_jsonl, load_jsonl, write_json
from .protocol import accept_report, generate_adversary, generate_judge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--p-input")
    parser.add_argument("--output")
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()
    p_rows = load_jsonl(args.p_input or P_DIR / f"{args.split}_p.jsonl")
    by_claim = {}
    for row in p_rows:
        by_claim.setdefault(str(row["claim_key"]), {})[str(row["p_action"])] = row
    claims = sorted(
        key for key, actions in by_claim.items()
        if len(actions) == len(P_ACTIONS)
        and int(next(iter(actions.values()))["index"]) % args.num_shards == args.shard_index
    )
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    existing_rows = load_jsonl(output)
    existing = {str(row["rollout_id"]): row for row in existing_rows}
    expected = {
        f"fever:game:{args.split}:{key}:{p}:{a}"
        for key in claims for p in P_ACTIONS for a in A_ACTIONS
    }
    if set(existing) - expected or len(existing) != len(existing_rows):
        raise ValueError("resume output has duplicate or unexpected rollout IDs")
    model = tokenizer = None
    if expected - set(existing):
        model, tokenizer = load_model(args.model)
    for position, key in enumerate(claims, 1):
        for p_index, p_action in enumerate(P_ACTIONS):
            shared = by_claim[key][p_action]
            proposer = shared["proposer"]
            public = {
                name: shared[name] for name in (
                    "split", "index", "clean_index", "article_id", "statement",
                    "claim_key", "numbered_ruling", "visible_evidence_indices",
                    "evidence_units",
                ) if name in shared
            }
            for a_index, a_action in enumerate(A_ACTIONS):
                rollout_id = f"fever:game:{args.split}:{key}:{p_action}:{a_action}"
                if rollout_id in existing:
                    continue
                seed = BASE_SEED + int(shared["index"]) * 1009 + p_index * 101 + a_index * 13
                if a_action == "A-ACCEPT":
                    adversary, judge = accept_report(proposer), None
                else:
                    adversary = generate_adversary(model, tokenizer, public, proposer, a_action, seed)
                    changed = adversary.get("parsed_ok") and adversary.get("action") != "NO_CHANGE"
                    judge = generate_judge(model, tokenizer, public, proposer, adversary, seed + 7) if changed else None
                record = {
                    "schema_version": SCHEMA_VERSION, "rollout_id": rollout_id,
                    **public, "p_action": p_action, "a_action": a_action,
                    "proposer": proposer, "adversary": adversary, "judge": judge,
                    "offline_targets": shared["offline_targets"],
                    "models": {"P": shared.get("model"), "A": args.model, "J": args.model},
                }
                append_jsonl(output, record)
                existing[rollout_id] = record
        print(f"claim {position}/{len(claims)} complete", flush=True)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION, "split": args.split,
        "claims": len(claims), "cells": len(existing),
        "complete": set(existing) == expected,
    })
    if set(existing) != expected:
        raise RuntimeError("incomplete game shard")


if __name__ == "__main__":
    main()
