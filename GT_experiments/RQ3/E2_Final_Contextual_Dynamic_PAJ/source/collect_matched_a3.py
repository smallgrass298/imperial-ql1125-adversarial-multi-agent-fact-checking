from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import agents as legacy
from multiagent import common

from . import SCHEMA_VERSION
from .config import BASE_SEED, MATCHED_A3_DIR, P_CACHE_DIR
from .io_utils import append_jsonl, index_unique, load_jsonl, write_json
from .prompts import report_block
from .protocol import _generate, parse_proposer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--p-input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--model", default=common.MODEL_NAME)
    return parser.parse_args()


def _legacy_report(generated: dict, visible, role: str) -> dict:
    parsed = parse_proposer(generated["raw_output"], visible, "P-DIRECT")
    parsed.update(generated)
    parsed["role"] = role
    parsed["strategy"] = f"MATCHED_A3_{role.upper()}"
    parsed["retry_called"] = False
    return parsed


def main():
    args = parse_args()
    p_input = Path(args.p_input or P_CACHE_DIR / f"{args.split}_p.jsonl")
    p_rows = [row for row in load_jsonl(p_input) if row.get("p_action") == "P-DIRECT"]
    p_rows = [row for row in p_rows if int(row["clean_index"]) % args.num_shards == args.shard_index]
    output = Path(args.output or MATCHED_A3_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    expected = {f"v15:a3:{args.split}:{row['claim_key']}" for row in p_rows}
    existing = index_unique(load_jsonl(output), "rollout_id") if output.exists() else {}
    if set(existing) - expected:
        raise ValueError("unexpected matched-A3 resume IDs")
    pending = expected - set(existing)
    print(
        f"V15 matched A3 {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(p_rows)} completed={len(existing)}",
        flush=True,
    )
    model = tokenizer = None
    if pending:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing CPU fallback")
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    for position, shared in enumerate(p_rows, 1):
        rollout_id = f"v15:a3:{args.split}:{shared['claim_key']}"
        if rollout_id not in pending:
            continue
        proposer = shared["proposer"]
        p_block = report_block("Proposer", proposer)
        a_prompt = legacy.adversary_prompt(shared["statement"], shared["numbered_ruling"], p_block)
        a_raw = _generate(model, tokenizer, a_prompt, 260, BASE_SEED + int(shared["clean_index"]) * 101 + 41, legacy.SYSTEM_MSG)
        adversary = _legacy_report(a_raw, shared["visible_evidence_indices"], "Adversary")
        transcript = p_block + "\n\n" + report_block("Adversary", adversary)
        j_prompt = legacy.judge_prompt(shared["statement"], shared["numbered_ruling"], transcript)
        j_raw = _generate(model, tokenizer, j_prompt, 260, BASE_SEED + int(shared["clean_index"]) * 101 + 53, legacy.SYSTEM_MSG)
        judge = _legacy_report(j_raw, shared["visible_evidence_indices"], "Judge")
        if judge.get("label") not in {0, 1, 2}:
            judge = {**judge, "label": proposer.get("label"), "evidence": proposer.get("evidence", []), "fallback_to_p": True}
        record = {
            "schema_version": SCHEMA_VERSION,
            "rollout_id": rollout_id,
            "split": args.split,
            "clean_index": shared["clean_index"],
            "claim_key": shared["claim_key"],
            "statement": shared["statement"],
            "numbered_ruling": shared["numbered_ruling"],
            "visible_evidence_indices": shared["visible_evidence_indices"],
            "p_action": "P-DIRECT",
            "proposer": proposer,
            "adversary": adversary,
            "judge": judge,
            "offline_targets": shared["offline_targets"],
            "p_report_hash": __import__("hashlib").sha256(str(proposer.get("raw_output", "")).encode()).hexdigest(),
            "model": args.model,
            "information_policy": {"generation_sees_gold": False, "shared_exact_p_direct": True},
        }
        append_jsonl(output, record)
        existing[rollout_id] = record
        pending.remove(rollout_id)
        print(f"claim {position}/{len(p_rows)} complete elapsed={(time.time()-started)/3600:.2f}h", flush=True)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION,
        "kind": "matched_a3",
        "split": args.split,
        "claims": len(p_rows),
        "observed": len(existing),
        "complete": set(existing) == expected,
    })
    if pending:
        raise RuntimeError(f"missing {len(pending)} matched A3 rows")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

