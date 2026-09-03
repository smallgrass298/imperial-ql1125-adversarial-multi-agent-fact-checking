from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import common

from . import SCHEMA_VERSION
from .config import A_ACTIONS, BASE_SEED, P_ACTIONS, P_CACHE_DIR, ROLLOUT_DIR
from .io_utils import append_jsonl, index_unique, load_jsonl, write_json
from .prompts import reordered_evidence
from .protocol import accept_report, generate_adversary, generate_judge


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--p-input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--a-model", default=common.MODEL_NAME)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--a-view", choices=("original", "stable_permuted"), default="original")
    parser.add_argument(
        "--run-tag",
        default="primary",
        help="Immutable identity for resumable outputs; use a new tag when model/view changes.",
    )
    return parser.parse_args()


def _load_models(a_name: str, j_name: str):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU model fallback")
    a_model, a_tok = common.load_model(a_name)
    if j_name == a_name:
        return a_model, a_tok, a_model, a_tok
    j_model, j_tok = common.load_model(j_name)
    return a_model, a_tok, j_model, j_tok


def main():
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    p_input = Path(args.p_input or P_CACHE_DIR / f"{args.split}_p.jsonl")
    p_rows = load_jsonl(p_input)
    by_claim: dict[str, dict[str, dict]] = {}
    for row in p_rows:
        by_claim.setdefault(str(row["claim_key"]), {})[str(row["p_action"])] = row
    claims = sorted(
        key for key, actions in by_claim.items()
        if len(actions) == len(P_ACTIONS)
        and int(next(iter(actions.values()))["clean_index"]) % args.num_shards == args.shard_index
    )
    if args.max_samples is not None:
        claims = claims[: args.max_samples]
    judge_name = args.judge_model or args.a_model
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    expected = {
        f"v15:game:{args.split}:{claim}:{p_action}:{a_action}:{args.a_view}:{args.run_tag}"
        for claim in claims for p_action in P_ACTIONS for a_action in A_ACTIONS
    }
    existing = index_unique(load_jsonl(output), "rollout_id") if output.exists() else {}
    if set(existing) - expected:
        raise ValueError("resume output has unexpected rollout IDs")
    for record in existing.values():
        models = record.get("models") or {}
        if (
            models.get("A") != args.a_model
            or models.get("J") != judge_name
            or record.get("a_view") != args.a_view
            or record.get("run_tag") != args.run_tag
        ):
            raise ValueError("resume output model/view/run-tag mismatch")
    pending = expected - set(existing)
    print(
        f"V15 game {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(claims)} cells={len(expected)} completed={len(existing)} view={args.a_view}",
        flush=True,
    )
    a_model = a_tok = j_model = j_tok = None
    if pending:
        a_model, a_tok, j_model, j_tok = _load_models(args.a_model, judge_name)
    created, started = 0, time.time()
    for position, claim_key in enumerate(claims, 1):
        for p_index, p_action in enumerate(P_ACTIONS):
            shared = by_claim[claim_key][p_action]
            proposer = shared["proposer"]
            public_row = {
                key: shared[key]
                for key in (
                    "split", "index", "clean_index", "article_id", "statement", "claim_key",
                    "exact_claim_key", "numbered_ruling", "visible_evidence_indices",
                    "filtered_verdict_sentence_indices", "evidence_filter_version",
                ) if key in shared
            }
            evidence_for_a = reordered_evidence(shared["numbered_ruling"], claim_key, args.a_view)
            for a_index, a_action in enumerate(A_ACTIONS):
                rollout_id = (
                    f"v15:game:{args.split}:{claim_key}:{p_action}:{a_action}:"
                    f"{args.a_view}:{args.run_tag}"
                )
                if rollout_id not in pending:
                    continue
                seed = BASE_SEED + int(shared["clean_index"]) * 1009 + p_index * 101 + a_index * 13
                if a_action == "A-ACCEPT":
                    adversary, judge = accept_report(proposer), None
                else:
                    adversary = generate_adversary(
                        a_model, a_tok, public_row, proposer, a_action, seed, evidence_for_a
                    )
                    changed = adversary.get("parsed_ok") and adversary.get("action") != "NO_CHANGE"
                    judge = (
                        generate_judge(j_model, j_tok, public_row, proposer, adversary, seed + 7)
                        if changed else None
                    )
                record = {
                    "schema_version": SCHEMA_VERSION,
                    "rollout_id": rollout_id,
                    **public_row,
                    "p_action": p_action,
                    "a_action": a_action,
                    "a_view": args.a_view,
                    "run_tag": args.run_tag,
                    "proposer": proposer,
                    "adversary": adversary,
                    "judge": judge,
                    "offline_targets": shared["offline_targets"],
                    "models": {"P": shared.get("model"), "A": args.a_model, "J": judge_name},
                    "information_policy": {
                        "generation_sees_gold": False,
                        "a_observes_public_p_report": True,
                        "judge_is_single_and_anonymous": True,
                        "judge_cannot_create_third_answer": True,
                        "a_evidence_view": args.a_view,
                        "gold_attached_after_generation": True,
                    },
                }
                append_jsonl(output, record)
                existing[rollout_id] = record
                pending.remove(rollout_id)
                created += 1
                if created % 10 == 0:
                    print(f"created={created} elapsed={(time.time()-started)/3600:.2f}h", flush=True)
        print(f"claim {position}/{len(claims)} complete", flush=True)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION,
        "kind": "complete_two_by_three_counterfactual_game",
        "split": args.split,
        "claims": len(claims),
        "expected_cells": len(expected),
        "observed_cells": len(existing),
        "complete": set(existing) == expected,
        "a_view": args.a_view,
        "run_tag": args.run_tag,
        "models": {"A": args.a_model, "J": judge_name},
    })
    if pending:
        raise RuntimeError(f"missing {len(pending)} game cells")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
