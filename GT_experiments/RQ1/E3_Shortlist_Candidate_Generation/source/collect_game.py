"""Reuse frozen P-FALSIFY and recollect shortlist-constrained A/Verifier only."""

from __future__ import annotations

import argparse
from pathlib import Path

from multiagent import common
from game_theory_experiments_v7.collect_game import claim_key
from game_theory_experiments_v8_evidence_game.parsing import synthetic_accept
from game_theory_experiments_v8_evidence_game.payoffs import materialise

from . import SCHEMA_VERSION
from .config import (
    A_ACTIONS, DEFAULT_BUDGETS, P_ACTION, RANKER_ARTIFACT, ROLLOUT_DIR,
    SOURCE_ROLLOUT_DIR,
)
from .runtime import append_jsonl, generate_adversary, generate_verifier, load_jsonl, write_json
from .shortlist import compact, load_ranker, rank_shortlists


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--source", default=None)
    parser.add_argument("--ranker", default=str(RANKER_ARTIFACT))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def _source(path):
    selected = {}
    for row in load_jsonl(path):
        if row.get("p_action") == P_ACTION and row.get("a_action") == "A-ACCEPT":
            selected.setdefault(int(row["index"]), row)
    return [selected[index] for index in sorted(selected)]


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    source = Path(args.source or SOURCE_ROLLOUT_DIR / f"{args.split}_game.jsonl")
    rows = [row for position, row in enumerate(_source(source)) if position % args.num_shards == args.shard_index]
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    completed = {row["rollout_id"] for row in load_jsonl(output)}
    expected = len(rows) * len(A_ACTIONS)
    ranker, ranker_version = load_ranker(args.ranker)
    model = tokenizer = None
    if len(completed) < expected:
        model, tokenizer = common.load_model(args.model)
    for position, source_row in enumerate(rows, 1):
        proposer = source_row["proposer"]
        context = {
            "statement": source_row["statement"],
            "numbered_ruling": source_row["numbered_ruling"],
            "proposer": proposer,
            "visible_evidence_indices": source_row["visible_evidence_indices"],
        }
        shortlists = rank_shortlists(context, ranker)
        for action in A_ACTIONS:
            rollout_id = f"v8.5:{args.split}:{int(source_row['index'])}:{action}"
            if rollout_id in completed:
                continue
            if action == "A-ACCEPT":
                adversary, verifier = synthetic_accept(proposer), None
            else:
                candidates = shortlists[action]
                if not candidates:
                    adversary, verifier = synthetic_accept(proposer), None
                    adversary.update({"strategy": action, "reason": "No legal shortlist candidates."})
                else:
                    adversary = generate_adversary(
                        model, tokenizer, context, action, proposer, candidates,
                        DEFAULT_BUDGETS.adversary,
                    )
                    verifier = None
                    if adversary.get("audit_decision") == "PROPOSE" and adversary.get("protocol_valid"):
                        candidate = next(item for item in candidates if item["candidate_id"].upper() == adversary["candidate_id"])
                        verifier = generate_verifier(
                            model, tokenizer, context, action, proposer, adversary,
                            candidate, DEFAULT_BUDGETS.verifier,
                        )
            record = materialise({
                "schema_version": SCHEMA_VERSION, "rollout_id": rollout_id,
                "split": args.split, "index": int(source_row["index"]),
                "claim_key": source_row.get("claim_key", claim_key(source_row["statement"])),
                "article_id": source_row["article_id"], "statement": source_row["statement"],
                "numbered_ruling": source_row["numbered_ruling"],
                "true_label": source_row["true_label"],
                "gold_evidence_sets": source_row["gold_evidence_sets"],
                "visible_evidence_indices": source_row["visible_evidence_indices"],
                "p_action": P_ACTION, "a_action": action,
                "p_view": source_row.get("p_view", {}), "a_view": source_row.get("a_view", {}),
                "candidate_shortlists": compact(shortlists),
                "proposer": proposer, "adversary": adversary, "arbiter": verifier,
                "model": args.model, "ranker_schema_version": ranker_version,
                "source_v8_2_rollout_id": source_row.get("rollout_id"),
            })
            append_jsonl(output, record)
            completed.add(rollout_id)
        print(f"claim {position}/{len(rows)} index={source_row['index']} complete", flush=True)
    observed = sum(value.startswith(f"v8.5:{args.split}:") for value in completed)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION, "split": args.split,
        "claims": len(rows), "num_shards": args.num_shards,
        "shard_index": args.shard_index, "expected_rollouts": expected,
        "observed_rollouts": observed, "actions": list(A_ACTIONS),
        "maximum_new_LLM_calls_per_claim": 4,
        "reused_roles": ["P"], "regenerated_roles": ["A", "Verifier"],
    })
    if observed != expected:
        raise RuntimeError(f"Incomplete V8.5 shard: {observed}/{expected}")


if __name__ == "__main__":
    main()

