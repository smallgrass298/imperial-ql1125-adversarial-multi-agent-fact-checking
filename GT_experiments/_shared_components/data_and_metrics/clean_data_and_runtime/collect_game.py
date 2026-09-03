"""Collect the complete V6.1 3x4 game for train or validation."""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v2.metrics import role_evidence_metrics

from . import SCHEMA_VERSION
from .config import (
    ADVERSARY_ACTIONS,
    DEFAULT_BUDGETS,
    PROPOSER_ACTIONS,
    REPO_ROOT,
    ROLLOUT_DIR,
)
from .evidence_views import adversary_view, proposer_view, union_view
from .parsing import synthetic_accept
from .payoffs import materialise
from .runtime import (
    append_jsonl,
    generate_adversary,
    generate_arbiter,
    generate_proposer,
    load_jsonl,
    split_path,
    write_json,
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
    parser.add_argument("--max-tok-proposer", type=int, default=DEFAULT_BUDGETS.proposer)
    parser.add_argument("--max-tok-adversary", type=int, default=DEFAULT_BUDGETS.adversary)
    parser.add_argument("--max-tok-arbiter", type=int, default=DEFAULT_BUDGETS.arbiter)
    return parser.parse_args()


def _small_view(view):
    return {key: value for key, value in view.items() if key != "numbered_text"}


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    output = Path(args.output or (
        ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl"
    ))
    rows = common.load_test_data(str(split_path(REPO_ROOT, args.split)))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    indexed = [(index, row) for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    existing = load_jsonl(output)
    completed = {row["rollout_id"] for row in existing}
    proposer_cache = {
        (int(row["index"]), row["p_action"]): row["proposer"]
        for row in existing
    }
    remaining = len(indexed) * len(PROPOSER_ACTIONS) * len(ADVERSARY_ACTIONS) - len(completed)
    print(
        f"V6.1 split={args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(indexed)} completed={len(completed)} remaining={remaining}",
        flush=True,
    )
    if remaining > 0:
        model, tokenizer = common.load_model(args.model)
    else:
        model = tokenizer = None
    started = time.time()
    created = 0
    for position, (index, row) in enumerate(indexed, 1):
        p_view = proposer_view(row["statement"], row["numbered_ruling"])
        gold_sets = row["gold_sets"]
        visible = row["kept_indices"]
        for p_action in PROPOSER_ACTIONS:
            cache_key = (index, p_action)
            proposer = proposer_cache.get(cache_key)
            if proposer is None:
                proposer = generate_proposer(
                    model, tokenizer, row, p_view, p_action, args.max_tok_proposer
                )
                proposer.update(role_evidence_metrics(proposer, gold_sets, visible))
                proposer_cache[cache_key] = proposer
            a_view = adversary_view(row["statement"], row["numbered_ruling"], proposer)
            public_union = union_view(row["numbered_ruling"], p_view, a_view)
            for a_action in ADVERSARY_ACTIONS:
                rollout_id = f"v6.1:{args.split}:{index}:{p_action}:{a_action}"
                if rollout_id in completed:
                    continue
                if a_action == "A-ACCEPT":
                    adversary = synthetic_accept(proposer)
                    arbiter = None
                else:
                    adversary = generate_adversary(
                        model,
                        tokenizer,
                        row,
                        a_view,
                        a_action,
                        proposer,
                        args.max_tok_adversary,
                    )
                    arbiter = generate_arbiter(
                        model,
                        tokenizer,
                        row,
                        public_union,
                        proposer,
                        adversary,
                        args.max_tok_arbiter,
                    )
                adversary.update(role_evidence_metrics(adversary, gold_sets, visible))
                if arbiter is not None:
                    arbiter.update(role_evidence_metrics(arbiter, gold_sets, visible))
                record = {
                    "schema_version": SCHEMA_VERSION,
                    "rollout_id": rollout_id,
                    "split": args.split,
                    "index": index,
                    "claim_key": claim_key(row["statement"]),
                    "article_id": row["article_id"],
                    "statement": row["statement"],
                    "numbered_ruling": row["numbered_ruling"],
                    "true_label": row["label"],
                    "gold_evidence_sets": [sorted(value) for value in gold_sets],
                    "visible_evidence_indices": sorted(visible),
                    "p_action": p_action,
                    "a_action": a_action,
                    "p_view": _small_view(p_view),
                    "a_view": _small_view(a_view),
                    "public_union": _small_view(public_union),
                    "proposer": proposer,
                    "adversary": adversary,
                    "arbiter": arbiter,
                    "model": args.model,
                }
                append_jsonl(output, materialise(record))
                completed.add(rollout_id)
                created += 1
                if created % 24 == 0:
                    print(f"created={created} elapsed={(time.time() - started) / 3600:.2f}h", flush=True)
        print(f"claim {position}/{len(indexed)} global_index={index} complete", flush=True)
    expected = len(indexed) * len(PROPOSER_ACTIONS) * len(ADVERSARY_ACTIONS)
    observed = sum(row_id.startswith(f"v6.1:{args.split}:") for row_id in completed)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION,
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "shard_claims": len(indexed),
        "expected_rollouts": expected,
        "observed_rollouts": observed,
        "new_rollouts": created,
        "p_actions": list(PROPOSER_ACTIONS),
        "a_actions": list(ADVERSARY_ACTIONS),
        "llm_calls_per_complete_claim": 21,
        "accept_is_zero_call": True,
        "model": args.model,
    })
    if observed != expected:
        raise RuntimeError(f"Incomplete shard: {observed}/{expected}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
