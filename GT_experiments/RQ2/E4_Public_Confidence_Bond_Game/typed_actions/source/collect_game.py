from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v13_bonded_paj.collect_game import proposer_block
from game_theory_experiments_v13_bonded_paj.parsing import generate_judge

from . import SCHEMA_VERSION
from .dual_adversary import generate_scoped_candidate
from .config import BASE_SEED, BONDS, ROLLOUT_DIR, SHARED_P_DIR


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--model", default=common.MODEL_NAME)
    return parser.parse_args()


def _hash(report: dict) -> str:
    return hashlib.sha256(str(report.get("raw_output", "")).encode()).hexdigest()


def _shared_hash(row: dict) -> str:
    return str(row.get("p_report_hash") or (row.get("hashes") or {}).get("p_report_sha256") or "")


def _gold(row: dict) -> tuple[int, list]:
    targets = row.get("offline_targets") or {}
    label = row.get("true_label", targets.get("true_label"))
    evidence = row.get("gold_evidence_sets", targets.get("gold_evidence_sets"))
    if label is None or evidence is None:
        raise KeyError("shared P row lacks offline targets")
    return int(label), evidence


def _default_input(split: str, shard: int, count: int) -> Path:
    return SHARED_P_DIR / f"{split}_shard{shard:02d}-of-{count:02d}.jsonl"


def main():
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    source = Path(args.input or _default_input(args.split, args.shard_index, args.num_shards))
    shared_rows = load_jsonl(source)
    if args.max_samples is not None:
        shared_rows = shared_rows[: args.max_samples]
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    expected = {
        f"v13.4:{args.split}:{row['claim_key']}:{bond}"
        for row in shared_rows for bond in BONDS
    }
    existing = load_jsonl(output)
    by_id = {str(row.get("rollout_id")): row for row in existing}
    if len(by_id) != len(existing):
        raise ValueError("duplicate rollout IDs in resume output")
    unexpected = set(by_id) - expected
    if unexpected:
        raise ValueError(f"resume output contains unexpected IDs: {sorted(unexpected)[:3]}")

    shared_by_key = {str(row["claim_key"]): row for row in shared_rows}
    for rollout_id, row in by_id.items():
        shared = shared_by_key[str(row.get("claim_key"))]
        expected_bond = rollout_id.rsplit(":", 1)[-1]
        if row.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"resume schema mismatch for {rollout_id}")
        if row.get("split") != args.split:
            raise ValueError(f"resume split mismatch for {rollout_id}")
        if str(row.get("bond")) != expected_bond:
            raise ValueError(f"resume bond mismatch for {rollout_id}")
        if row.get("evidence_filter_version") != shared.get("evidence_filter_version"):
            raise ValueError(f"resume evidence-filter mismatch for {rollout_id}")
        if str(row.get("p_report_hash")) != _shared_hash(shared):
            raise ValueError(f"resume P hash mismatch for {rollout_id}")
        for field in ("label_candidate", "evidence_candidate"):
            candidate = row.get(field)
            if not isinstance(candidate, dict) or "parsed_ok" not in candidate:
                raise ValueError(f"resume {field} is missing for {rollout_id}")

    pending = expected - set(by_id)
    print(
        f"V13.4 {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(shared_rows)} cells={len(expected)} completed={len(by_id)}",
        flush=True,
    )
    model = tokenizer = None
    if pending:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable on this GPU job; refusing CPU fallback. "
                "Resubmit on a healthy L40S node."
            )
        model, tokenizer = common.load_model(args.model)

    created, started = 0, time.time()
    for position, shared in enumerate(shared_rows, 1):
        proposer = shared["proposer"]
        observed_hash, declared_hash = _hash(proposer), _shared_hash(shared)
        if not declared_hash or observed_hash != declared_hash:
            raise ValueError(f"shared P hash mismatch for {shared.get('claim_key')}")
        for bond_position, bond in enumerate(BONDS):
            rollout_id = f"v13.4:{args.split}:{shared['claim_key']}:{bond}"
            if rollout_id not in pending:
                continue
            seed = BASE_SEED + int(shared.get("index", shared.get("clean_index"))) * 101 + bond_position * 19
            label_candidate = generate_scoped_candidate(
                model, tokenizer, shared["statement"], shared["numbered_ruling"],
                proposer_block(proposer), bond, proposer,
                shared["visible_evidence_indices"], seed, "LABEL",
            )
            evidence_candidate = generate_scoped_candidate(
                model, tokenizer, shared["statement"], shared["numbered_ruling"],
                proposer_block(proposer), bond, proposer,
                shared["visible_evidence_indices"], seed + 17, "EVIDENCE",
            )
            # Each action has its own counterfactual Judge.  This is the key
            # difference from V13.3: the chooser sees an explicit label audit
            # and an explicit evidence-only audit rather than one mixed report.
            label_judge = None
            if label_candidate.get("parsed_ok") and int(label_candidate.get("label", -1)) != int(proposer.get("label", -2)):
                label_judge = generate_judge(
                    model, tokenizer, shared["statement"], shared["numbered_ruling"],
                    shared["claim_key"], proposer, label_candidate, seed + 31,
                )
            evidence_judge = None
            p_evidence = sorted({int(v) for v in proposer.get("evidence", [])})
            a_evidence = sorted({int(v) for v in evidence_candidate.get("evidence", [])})
            if evidence_candidate.get("parsed_ok") and a_evidence != p_evidence:
                evidence_judge = generate_judge(
                    model, tokenizer, shared["statement"], shared["numbered_ruling"],
                    shared["claim_key"], proposer, evidence_candidate, seed + 47,
                )
            true_label, gold_evidence = _gold(shared)
            record = {
                "schema_version": SCHEMA_VERSION,
                "rollout_id": rollout_id,
                "split": args.split,
                "index": int(shared.get("index", shared.get("clean_index"))),
                "claim_key": shared["claim_key"],
                "exact_claim_key": shared.get("exact_claim_key"),
                "article_id": shared.get("article_id", ""),
                "statement": shared["statement"],
                "numbered_ruling": shared["numbered_ruling"],
                "visible_evidence_indices": shared["visible_evidence_indices"],
                "filtered_verdict_sentence_indices": shared.get("filtered_verdict_sentence_indices", []),
                "evidence_filter_version": shared.get("evidence_filter_version"),
                "bond": bond,
                "confidence": shared.get("confidence") or shared.get("label_confidence"),
                "p_report_hash": observed_hash,
                "p_prompt_hash": shared.get("p_prompt_hash") or (shared.get("hashes") or {}).get("proposer_prompt_sha256"),
                "proposer": proposer,
                "adversary_candidate": label_candidate,
                "counterfactual_judge": label_judge,
                "label_candidate": label_candidate,
                "evidence_candidate": evidence_candidate,
                "label_judge": label_judge,
                "evidence_judge": evidence_judge,
                "true_label": true_label,
                "gold_evidence_sets": gold_evidence,
                "model": args.model,
                "information_policy": {
                    "generation_sees_gold": False,
                    "a_sees_p_report_and_public_bond": True,
                    "a_does_not_self_report_action": True,
                    "a_reports_label_and_evidence_candidates_separately": True,
                    "evidence_audit_cannot_change_label": True,
                    "judge_sees_bond": False,
                    "judge_is_counterfactually_collected_before_train_only_gate": True,
                    "gold_attached_after_generation": True,
                },
            }
            append_jsonl(output, record)
            pending.remove(rollout_id)
            by_id[rollout_id] = record
            created += 1
            if created % 10 == 0:
                print(f"created={created} elapsed={(time.time()-started)/3600:.2f}h", flush=True)
        print(f"claim {position}/{len(shared_rows)} complete", flush=True)

    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION,
        "split": args.split,
        "source": str(source),
        "claims": len(shared_rows),
        "expected_rollouts": len(expected),
        "observed_rollouts": len(by_id),
        "complete_two_bond_counterfactual": set(by_id) == expected,
    })
    if pending:
        raise RuntimeError(f"missing {len(pending)} rollout cells")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
