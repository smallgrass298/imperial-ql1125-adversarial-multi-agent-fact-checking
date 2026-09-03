"""Collect both bond counterfactuals from one cached strong P report.

Each shared-P row is expanded into exactly two cells.  A observes HIGH or LOW
and makes one ACCEPT/CHALLENGE move.  A valid challenge is scored once by the
same anonymous Judge.  Gold is attached only after all text generation has
finished, when :func:`payoffs.materialise` computes offline metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from multiagent import agents as legacy_prompts
from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json

from . import SCHEMA_VERSION
from .config import BASE_SEED, BONDS, BUDGETS, ROLLOUT_DIR, SHARED_P_DIR
from .parsing import generate_adversary, generate_judge
from .payoffs import materialise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--input", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def _label_name(label):
    return common.TARGET_NAMES[label] if label in {0, 1, 2} else "Unparseable"


def proposer_block(proposer):
    evidence = ", ".join(map(str, proposer.get("evidence", [])))
    return "\n".join((
        "[Proposer]",
        f"VERDICT: {_label_name(proposer.get('label'))}",
        f"EVIDENCE_SENTENCES: [{evidence}]",
        f"REASON: {proposer.get('reason', '')}",
    ))


def _p_hash(proposer):
    return hashlib.sha256(str(proposer.get("raw_output", "")).encode("utf-8")).hexdigest()


def _seed(index, bond_position, offset):
    return BASE_SEED + int(index) * 101 + bond_position * 17 + offset


def _shared_index(shared):
    return int(shared.get("index", shared.get("clean_index")))


def _shared_p_hash(shared):
    return str(
        shared.get("p_report_hash")
        or (shared.get("hashes") or {}).get("p_report_sha256")
        or ""
    )


def _shared_prompt_hash(shared):
    return shared.get("p_prompt_hash") or (
        shared.get("hashes") or {}
    ).get("proposer_prompt_sha256")


def _shared_confidence(shared):
    return shared.get("confidence") or shared.get("label_confidence")


def _shared_gold(shared):
    targets = shared.get("offline_targets") or {}
    true_label = shared.get("true_label", targets.get("true_label"))
    evidence = shared.get("gold_evidence_sets", targets.get("gold_evidence_sets"))
    if true_label is None or evidence is None:
        raise KeyError("shared P row is missing its offline targets")
    return {"true_label": int(true_label), "gold_evidence_sets": evidence}


def _default_input(split, shard, count):
    return SHARED_P_DIR / f"{split}_shard{shard:02d}-of-{count:02d}.jsonl"


def _expected_cells(shared_rows, split):
    expected = {}
    seen_claims = set()
    for shared in shared_rows:
        claim = str(shared.get("claim_key", ""))
        if not claim or claim in seen_claims:
            raise ValueError(f"shared-P input has missing/duplicate claim_key {claim!r}")
        seen_claims.add(claim)
        observed_hash = _p_hash(shared["proposer"])
        declared_hash = _shared_p_hash(shared)
        if not declared_hash or declared_hash != observed_hash:
            raise ValueError(f"shared-P cache hash mismatch for {claim}")
        if not shared.get("evidence_filter_version"):
            raise ValueError(f"shared-P row has no evidence_filter_version for {claim}")
        for bond in BONDS:
            rollout_id = f"v13:{split}:{claim}:{bond}"
            expected[rollout_id] = (shared, bond)
    return expected


def _validate_existing(existing, expected, split):
    completed = set()
    for row in existing:
        rollout_id = str(row.get("rollout_id", ""))
        if not rollout_id or rollout_id in completed:
            raise ValueError(f"duplicate/missing existing rollout_id {rollout_id!r}")
        if rollout_id not in expected:
            raise ValueError(f"existing rollout is outside current input: {rollout_id}")
        shared, bond = expected[rollout_id]
        claim = str(shared["claim_key"])
        if str(row.get("split")) != split or str(row.get("claim_key")) != claim:
            raise ValueError(f"existing split/claim mismatch for {rollout_id}")
        if str(row.get("bond")) != bond:
            raise ValueError(f"existing bond mismatch for {rollout_id}")
        expected_hash = _shared_p_hash(shared)
        if str(row.get("p_report_hash")) != expected_hash:
            raise ValueError(f"existing P hash differs for {rollout_id}")
        if _p_hash(row.get("proposer") or {}) != expected_hash:
            raise ValueError(f"existing raw P report differs for {rollout_id}")
        if row.get("evidence_filter_version") != shared.get("evidence_filter_version"):
            raise ValueError(f"existing evidence filter differs for {rollout_id}")
        expected_prompt_hash = _shared_prompt_hash(shared)
        if expected_prompt_hash and row.get("p_prompt_hash") != expected_prompt_hash:
            raise ValueError(f"existing P prompt hash differs for {rollout_id}")
        completed.add(rollout_id)
    return completed


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    source = Path(args.input or _default_input(args.split, args.shard_index, args.num_shards))
    shared_rows = load_jsonl(source)
    if args.max_samples is not None:
        shared_rows = shared_rows[: args.max_samples]
    output = Path(
        args.output
        or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl"
    )
    existing = load_jsonl(output)
    expected_cells = _expected_cells(shared_rows, args.split)
    completed = _validate_existing(existing, expected_cells, args.split)
    expected = len(expected_cells)
    pending = set(expected_cells) - completed
    print(
        f"V13 game {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(shared_rows)} cells={expected} completed={len(completed)}",
        flush=True,
    )
    model = tokenizer = None
    if pending:
        model, tokenizer = common.load_model(args.model)
    created, started = 0, time.time()
    for position, shared in enumerate(shared_rows, 1):
        proposer = shared["proposer"]
        observed_hash = _p_hash(proposer)
        expected_hash = _shared_p_hash(shared) or observed_hash
        if observed_hash != expected_hash:
            raise RuntimeError(f"P cache hash mismatch for {shared.get('claim_key')}")
        for bond_position, bond in enumerate(BONDS):
            rollout_id = f"v13:{args.split}:{shared['claim_key']}:{bond}"
            if rollout_id not in pending:
                continue
            adversary = generate_adversary(
                model,
                tokenizer,
                shared["statement"],
                shared["numbered_ruling"],
                proposer_block(proposer),
                bond,
                proposer,
                shared["visible_evidence_indices"],
                _seed(_shared_index(shared), bond_position, 11),
                max_tokens=BUDGETS.adversary,
                retry_max_tokens=BUDGETS.adversary_retry,
            )
            judge = None
            if adversary.get("parsed_ok") and adversary.get("action") == "CHALLENGE":
                judge = generate_judge(
                    model,
                    tokenizer,
                    shared["statement"],
                    shared["numbered_ruling"],
                    shared["claim_key"],
                    proposer,
                    adversary,
                    _seed(_shared_index(shared), bond_position, 31),
                    max_tokens=BUDGETS.judge,
                    retry_max_tokens=BUDGETS.judge_retry,
                )
            public_record = {
                "schema_version": SCHEMA_VERSION,
                "rollout_id": rollout_id,
                "split": args.split,
                "index": _shared_index(shared),
                "claim_key": shared["claim_key"],
                "exact_claim_key": shared.get("exact_claim_key"),
                "article_id": shared.get("article_id", ""),
                "statement": shared["statement"],
                "numbered_ruling": shared["numbered_ruling"],
                "visible_evidence_indices": shared["visible_evidence_indices"],
                "filtered_verdict_sentence_indices": shared.get(
                    "filtered_verdict_sentence_indices", []
                ),
                "evidence_filter_version": shared.get("evidence_filter_version"),
                "bond": bond,
                "confidence": _shared_confidence(shared),
                "p_report_hash": observed_hash,
                "p_prompt_hash": _shared_prompt_hash(shared),
                "proposer": proposer,
                "adversary": adversary,
                "judge": judge,
                "model": args.model,
                "information_policy": {
                    "generation_sees_gold": False,
                    "a_sees_p_report_and_bond": True,
                    "judge_sees_bond": False,
                    "exactly_one_judge_generation_per_valid_challenge": True,
                    "gold_attached_after_generation": True,
                },
            }
            record = materialise(
                public_record,
                margin=0.0,
                gold=_shared_gold(shared),
            )
            append_jsonl(output, record)
            completed.add(rollout_id)
            pending.remove(rollout_id)
            created += 1
            if created % 10 == 0:
                print(f"created={created} elapsed={(time.time()-started)/3600:.2f}h", flush=True)
        print(f"claim {position}/{len(shared_rows)} complete", flush=True)
    observed = len(completed)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION,
        "split": args.split,
        "source": str(source),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "claims": len(shared_rows),
        "expected_rollouts": expected,
        "observed_rollouts": observed,
        "complete_two_bond_counterfactual": observed == expected,
        "bonds": list(BONDS),
        "shared_p_reused_byte_for_byte": True,
        "judge_bond_blind": True,
        "gold_visible_during_generation": False,
    })
    if observed != expected:
        raise RuntimeError(f"Incomplete V13 shard {observed}/{expected}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
