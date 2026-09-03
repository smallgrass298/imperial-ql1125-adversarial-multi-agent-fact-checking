"""Re-use frozen V7 P-FALSIFY reports and recollect only V8 A/verifier audits."""

from __future__ import annotations

import argparse
from pathlib import Path

from multiagent import common
from game_theory_experiments_v6_1.evidence_views import proposer_view
from game_theory_experiments_v7.collect_game import claim_key

from . import SCHEMA_VERSION
from .config import AUDIT_ACTIONS, DEFAULT_BUDGETS, P_ACTION, REPO_ROOT, ROLLOUT_DIR
from .parsing import synthetic_accept
from .payoffs import materialise
from .runtime import append_jsonl, generate_adversary, generate_arbiter, load_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--source", default=None)
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def _source_rows(path):
    selected = {}
    for row in load_jsonl(path):
        if row.get("p_action") == P_ACTION and row.get("a_action") == "A-ACCEPT":
            selected.setdefault(int(row["index"]), row)
    return [selected[index] for index in sorted(selected)]


def _small(view):
    return {key: value for key, value in view.items() if key != "numbered_text"}


def main():
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    source = Path(args.source or REPO_ROOT / "game_theory_experiments_v7" / "rollouts" / f"{args.split}_game.jsonl")
    rows = _source_rows(source)
    if args.max_samples is not None:
        rows = rows[:args.max_samples]
    rows = [row for position, row in enumerate(rows) if position % args.num_shards == args.shard_index]
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    existing = load_jsonl(output)
    completed = {row["rollout_id"] for row in existing}
    expected = len(rows) * (1 + len(AUDIT_ACTIONS))
    print(f"V8 {args.split} shard={args.shard_index}/{args.num_shards} claims={len(rows)} cells={expected} completed={len(completed)}", flush=True)
    model = tokenizer = None
    if len(completed) < expected:
        model, tokenizer = common.load_model(args.model)
    for position, source_row in enumerate(rows, 1):
        index = int(source_row["index"])
        row = {
            "statement": source_row["statement"], "numbered_ruling": source_row["numbered_ruling"],
        }
        board = proposer_view(row["statement"], row["numbered_ruling"], limit=0)
        proposer = source_row["proposer"]
        for action in ("A-ACCEPT",) + AUDIT_ACTIONS:
            rollout_id = f"v8:{args.split}:{index}:{action}"
            if rollout_id in completed:
                continue
            if action == "A-ACCEPT":
                adversary, arbiter = synthetic_accept(proposer), None
            else:
                adversary = generate_adversary(
                    model, tokenizer, row, board, action, proposer, DEFAULT_BUDGETS.adversary
                )
                arbiter = None
                if adversary.get("audit_decision") == "PROPOSE" and adversary.get("protocol_valid"):
                    arbiter = generate_arbiter(
                        model, tokenizer, row, board, action, proposer, adversary, DEFAULT_BUDGETS.arbiter
                    )
            record = materialise({
                "schema_version": SCHEMA_VERSION, "rollout_id": rollout_id,
                "split": args.split, "index": index,
                "claim_key": source_row.get("claim_key", claim_key(row["statement"])),
                "article_id": source_row["article_id"], "statement": row["statement"],
                "numbered_ruling": row["numbered_ruling"], "true_label": source_row["true_label"],
                "gold_evidence_sets": source_row["gold_evidence_sets"],
                "visible_evidence_indices": source_row["visible_evidence_indices"],
                "p_action": P_ACTION, "a_action": action,
                "p_view": source_row.get("p_view", _small(board)), "a_view": _small(board),
                "proposer": proposer, "adversary": adversary, "arbiter": arbiter,
                "model": args.model, "source_v7_rollout_id": source_row.get("rollout_id"),
            })
            append_jsonl(output, record)
            completed.add(rollout_id)
        print(f"claim {position}/{len(rows)} index={index} complete", flush=True)
    observed = sum(value.startswith(f"v8:{args.split}:") for value in completed)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION, "split": args.split,
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "claims": len(rows), "expected_rollouts": expected, "observed_rollouts": observed,
        "reused_p_action": P_ACTION, "maximum_new_llm_calls_per_claim": 6,
        "source": str(source), "complete_factorial": True,
    })
    if observed != expected:
        raise RuntimeError(f"Incomplete V8 shard: {observed}/{expected}")


if __name__ == "__main__":
    main()

