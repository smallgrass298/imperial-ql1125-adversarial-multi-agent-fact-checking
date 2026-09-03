"""Collect resumable full 4x4 P/A rollouts with one blind verdict per claim."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v2.metrics import role_evidence_metrics

from .config import (
    ADVERSARY_STRATEGIES,
    DEFAULT_BUDGETS,
    PROPOSER_STRATEGIES,
    REPO_ROOT,
    ROLLOUT_DIR,
)
from .runtime import (
    append_jsonl,
    generate_adversary,
    generate_blind_judge,
    generate_pair_judge,
    generate_proposer,
    load_jsonl,
    split_path,
    write_json,
)


def full_pairs():
    return tuple(
        (p_strategy, a_strategy)
        for p_strategy in PROPOSER_STRATEGIES
        for a_strategy in ADVERSARY_STRATEGIES
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), default="train")
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-tok-proposer", type=int, default=DEFAULT_BUDGETS.proposer)
    parser.add_argument("--max-tok-adversary", type=int, default=DEFAULT_BUDGETS.adversary)
    parser.add_argument("--max-tok-blind", type=int, default=DEFAULT_BUDGETS.blind_judge)
    parser.add_argument("--max-tok-pair-judge", type=int, default=DEFAULT_BUDGETS.pair_judge)
    return parser.parse_args()


def _recover_claim_cache(existing, index):
    claim_rows = [row for row in existing if row["index"] == index]
    p_cache = {}
    blind = None
    for record in claim_rows:
        p_cache.setdefault(record["p_strategy"], record["proposer"])
        if blind is None:
            blind = record.get("blind_judge")
    return p_cache, blind


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    output = args.output or str(
        ROLLOUT_DIR
        / f"{args.split}_full_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl"
    )
    path = Path(output)
    all_rows = common.load_test_data(str(split_path(REPO_ROOT, args.split)))
    if args.max_samples is not None:
        all_rows = all_rows[: args.max_samples]
    indexed_rows = [
        (index, row)
        for index, row in enumerate(all_rows)
        if index % args.num_shards == args.shard_index
    ]
    existing = load_jsonl(path)
    completed = {record["rollout_id"] for record in existing}
    print(
        f"split={args.split} total_claims={len(all_rows)} "
        f"shard={args.shard_index}/{args.num_shards} "
        f"shard_claims={len(indexed_rows)} existing={len(existing)}"
    )
    model, tokenizer = common.load_model(args.model)
    started = time.time()
    new_count = 0
    for local_position, (index, row) in enumerate(indexed_rows, 1):
        p_cache, blind = _recover_claim_cache(existing, index)
        if blind is None:
            blind = generate_blind_judge(
                model, tokenizer, row, args.max_tok_blind
            )
            blind.update(
                role_evidence_metrics(
                    blind, row["gold_sets"], row["kept_indices"]
                )
            )
        for p_strategy, a_strategy in full_pairs():
            rollout_id = f"{args.split}:{index}:{p_strategy}:{a_strategy}"
            if rollout_id in completed:
                continue
            if p_strategy not in p_cache:
                proposer = generate_proposer(
                    model,
                    tokenizer,
                    row,
                    p_strategy,
                    args.max_tok_proposer,
                )
                proposer.update(
                    role_evidence_metrics(
                        proposer, row["gold_sets"], row["kept_indices"]
                    )
                )
                p_cache[p_strategy] = proposer
            proposer = p_cache[p_strategy]
            adversary = generate_adversary(
                model,
                tokenizer,
                row,
                proposer,
                a_strategy,
                args.max_tok_adversary,
            )
            adversary.update(
                role_evidence_metrics(
                    adversary, row["gold_sets"], row["kept_indices"]
                )
            )
            pair_judge = generate_pair_judge(
                model,
                tokenizer,
                row,
                proposer,
                adversary,
                blind,
                args.max_tok_pair_judge,
            )
            record = {
                "schema_version": 5,
                "rollout_id": rollout_id,
                "split": args.split,
                "index": index,
                "article_id": row["article_id"],
                "statement": row["statement"],
                "numbered_ruling": row["numbered_ruling"],
                "true_label": row["label"],
                "gold_evidence_sets": [
                    sorted(value) for value in row["gold_sets"]
                ],
                "visible_evidence_indices": sorted(row["kept_indices"]),
                "p_strategy": p_strategy,
                "a_strategy": a_strategy,
                "proposer": proposer,
                "adversary": adversary,
                "blind_judge": blind,
                "pair_judge": pair_judge,
                "model": args.model,
            }
            append_jsonl(path, record)
            existing.append(record)
            completed.add(rollout_id)
            new_count += 1
            if new_count % 16 == 0:
                elapsed = time.time() - started
                print(
                    f"new={new_count} complete={len(completed)} "
                    f"elapsed={elapsed / 3600:.2f}h"
                )
        print(
            f"claim {local_position}/{len(indexed_rows)} "
            f"(global_index={index}) complete"
        )
    write_json(
        path.with_suffix(".manifest.json"),
        {
            "schema_version": 5,
            "split": args.split,
            "total_claims_before_sharding": len(all_rows),
            "shard_claims": len(indexed_rows),
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "expected_rollouts": len(indexed_rows) * 16,
            "observed_rollouts": len(completed),
            "new_rollouts": new_count,
            "full_factorial": True,
            "blind_calls_expected": len(indexed_rows),
            "model": args.model,
            "budgets": {
                "proposer": args.max_tok_proposer,
                "adversary": args.max_tok_adversary,
                "blind_judge": args.max_tok_blind,
                "pair_judge": args.max_tok_pair_judge,
            },
        },
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
