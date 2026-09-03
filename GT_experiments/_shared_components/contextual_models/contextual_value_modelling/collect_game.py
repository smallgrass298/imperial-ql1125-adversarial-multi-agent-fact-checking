"""Collect the complete V7 3-P by 3-A empirical sequential game."""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v6_1.evidence_views import adversary_view, proposer_view, union_view

from . import SCHEMA_VERSION
from .config import ADVERSARY_ACTIONS, DEFAULT_BUDGETS, PROPOSER_ACTIONS, REPO_ROOT, ROLLOUT_DIR
from .parsing import synthetic_accept
from .payoffs import materialise
from .runtime import (
    append_jsonl, generate_adversary, generate_arbiter, generate_proposer,
    load_jsonl, split_path, write_json,
)


def claim_key(statement):
    normalised = re.sub(r"\s+", " ", str(statement).strip().lower())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def _small(view):
    return {key: value for key, value in view.items() if key != "numbered_text"}


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    rows = common.load_test_data(str(split_path(REPO_ROOT, args.split)))
    if args.max_samples is not None:
        rows = rows[:args.max_samples]
    indexed = [(index, row) for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    existing = load_jsonl(output)
    completed = {row["rollout_id"] for row in existing}
    p_cache = {(int(row["index"]), row["p_action"]): row["proposer"] for row in existing}
    expected = len(indexed) * len(PROPOSER_ACTIONS) * len(ADVERSARY_ACTIONS)
    print(f"V7 {args.split} shard={args.shard_index}/{args.num_shards} claims={len(indexed)} cells={expected} completed={len(completed)}", flush=True)
    model = tokenizer = None
    if len(completed) < expected:
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    created = 0
    for position, (index, row) in enumerate(indexed, 1):
        p_view = proposer_view(row["statement"], row["numbered_ruling"])
        for p_action in PROPOSER_ACTIONS:
            proposer = p_cache.get((index, p_action))
            if proposer is None:
                proposer = generate_proposer(model, tokenizer, row, p_view, p_action, DEFAULT_BUDGETS.proposer)
                proposer.update(role_evidence_metrics(proposer, row["gold_sets"], row["kept_indices"]))
                p_cache[(index, p_action)] = proposer
            a_view = adversary_view(row["statement"], row["numbered_ruling"], proposer)
            public = union_view(row["numbered_ruling"], p_view, a_view)
            for a_action in ADVERSARY_ACTIONS:
                rollout_id = f"v7:{args.split}:{index}:{p_action}:{a_action}"
                if rollout_id in completed:
                    continue
                if a_action == "A-ACCEPT":
                    adversary = synthetic_accept(proposer)
                    arbiter = None
                else:
                    adversary = generate_adversary(model, tokenizer, row, a_view, a_action, proposer, DEFAULT_BUDGETS.adversary)
                    arbiter = generate_arbiter(model, tokenizer, row, public, proposer, adversary, DEFAULT_BUDGETS.arbiter)
                adversary.update(role_evidence_metrics(adversary, row["gold_sets"], row["kept_indices"]))
                if arbiter is not None:
                    arbiter.update(role_evidence_metrics(arbiter, row["gold_sets"], row["kept_indices"]))
                record = materialise({
                    "schema_version": SCHEMA_VERSION,
                    "rollout_id": rollout_id,
                    "split": args.split,
                    "index": index,
                    "claim_key": claim_key(row["statement"]),
                    "article_id": row["article_id"],
                    "statement": row["statement"],
                    "numbered_ruling": row["numbered_ruling"],
                    "true_label": row["label"],
                    "gold_evidence_sets": [sorted(value) for value in row["gold_sets"]],
                    "visible_evidence_indices": sorted(row["kept_indices"]),
                    "p_action": p_action,
                    "a_action": a_action,
                    "p_view": _small(p_view),
                    "a_view": _small(a_view),
                    "public_union": _small(public),
                    "proposer": proposer,
                    "adversary": adversary,
                    "arbiter": arbiter,
                    "model": args.model,
                })
                append_jsonl(output, record)
                completed.add(rollout_id)
                created += 1
                if created % 18 == 0:
                    print(f"created={created} elapsed={(time.time() - started) / 3600:.2f}h", flush=True)
        print(f"claim {position}/{len(indexed)} index={index} complete", flush=True)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION,
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "claims": len(indexed),
        "expected_rollouts": expected,
        "observed_rollouts": sum(value.startswith(f"v7:{args.split}:") for value in completed),
        "llm_calls_per_claim": 15,
        "complete_factorial": True,
    })
    if sum(value.startswith(f"v7:{args.split}:") for value in completed) != expected:
        raise RuntimeError("Incomplete V7 shard")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

