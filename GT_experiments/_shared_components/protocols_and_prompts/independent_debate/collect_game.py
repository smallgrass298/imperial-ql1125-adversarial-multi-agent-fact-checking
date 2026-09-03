"""Collect the complete V11 2P x 2A independent debate game."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v9_p_strategy_audit.audit import (
    clean_split,
    load_split,
    p_groups,
    test_keys,
)

from . import SCHEMA_VERSION
from .config import A_ACTIONS, BUDGETS, P_ACTIONS, ROLLOUT_DIR, SOURCE, TEST_TSV
from .parsing import generate_adversary, generate_judge, generate_rebuttal, generate_scout
from .payoffs import materialise
from .prompts import adversary_prompt, judge_prompt, rebuttal_prompt, scout_prompt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--test-tsv", default=str(TEST_TSV))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def clean_source(source, split, test_tsv):
    raw_train, _ = load_split(source, "train")
    raw_valid, _ = load_split(source, "valid")
    held = test_keys(test_tsv)
    valid = clean_split(raw_valid, held)
    valid_keys = {row["claim_key"] for row in valid}
    records = clean_split(raw_train, held | valid_keys) if split == "train" else valid
    return p_groups(records)


def label_name(value):
    return common.TARGET_NAMES[value] if value in {0, 1, 2} else "Unparseable"


def role_block(title, role):
    evidence = ", ".join(map(str, role.get("evidence", []))) or "none"
    return "\n".join([
        f"[{title}]",
        f"VERDICT: {label_name(role.get('label'))}",
        f"EVIDENCE_SENTENCES: [{evidence}]",
        f"CLAIM_COMPONENTS: {role.get('claim_components', '')}",
        f"REASON: {role.get('reason', '')}",
    ])


def rebuttal_block(role):
    if role is None:
        return "NONE"
    evidence = ", ".join(map(str, role.get("evidence", []))) or "none"
    return "\n".join([
        "[P Rebuttal]", f"DECISION: {role.get('decision', 'UNKNOWN')}",
        f"VERDICT: {label_name(role.get('label'))}",
        f"EVIDENCE_SENTENCES: [{evidence}]",
        f"RESPONSE: {role.get('reason', '')}",
    ])


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    game = clean_source(args.source, args.split, args.test_tsv)
    indices = sorted(game)
    if args.max_samples is not None:
        indices = indices[:args.max_samples]
    indices = [index for position, index in enumerate(indices) if position % args.num_shards == args.shard_index]
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl")
    existing = load_jsonl(output) if output.exists() else []
    completed = {row["rollout_id"] for row in existing}
    scout_cache = {int(row["index"]): row["scout"] for row in existing}
    a_cache = {
        (int(row["index"]), row["a_action"]): row["adversary"]
        for row in existing
    }
    expected = len(indices) * len(P_ACTIONS) * len(A_ACTIONS)
    print(
        f"V11 {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(indices)} cells={expected} completed={len(completed)}",
        flush=True,
    )
    model = tokenizer = None
    if len(completed) < expected:
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    created = 0
    for position, index in enumerate(indices, 1):
        cells = game[index]
        base = cells[P_ACTIONS[0]]
        evidence_board = base["numbered_ruling"]
        visible = base["visible_evidence_indices"]
        scout = scout_cache.get(index)
        if scout is None:
            scout = generate_scout(
                model, tokenizer,
                scout_prompt(base["statement"], evidence_board), BUDGETS.scout,
            )
            scout_cache[index] = scout
        for a_action in A_ACTIONS:
            adversary = a_cache.get((index, a_action))
            if adversary is None:
                adversary = generate_adversary(
                    model, tokenizer,
                    adversary_prompt(a_action, base["statement"], evidence_board),
                    a_action, visible, BUDGETS.adversary,
                )
                a_cache[(index, a_action)] = adversary
            for p_action in P_ACTIONS:
                rollout_id = f"v11:{args.split}:{index}:{p_action}:{a_action}"
                if rollout_id in completed:
                    continue
                proposer = cells[p_action]["proposer"]
                p_block = role_block("Proposer", proposer)
                a_block = role_block("Independent Adversary", adversary)
                rebuttal = None
                if (
                    proposer.get("label") in {0, 1, 2}
                    and adversary.get("label") in {0, 1, 2}
                    and proposer.get("label") != adversary.get("label")
                ):
                    rebuttal = generate_rebuttal(
                        model, tokenizer,
                        rebuttal_prompt(
                            base["statement"], evidence_board, p_block, a_block,
                        ),
                        visible, BUDGETS.rebuttal,
                    )
                p_candidate = (
                    rebuttal if rebuttal and rebuttal.get("parsed_ok") else proposer
                )
                judge = generate_judge(
                    model, tokenizer,
                    judge_prompt(
                        base["statement"], evidence_board, p_block, a_block,
                        rebuttal_block(rebuttal),
                    ),
                    p_candidate, adversary, visible, BUDGETS.judge,
                )
                record = materialise({
                    "schema_version": SCHEMA_VERSION,
                    "rollout_id": rollout_id, "split": args.split,
                    "index": index, "claim_key": base["claim_key"],
                    "article_id": base.get("article_id", ""),
                    "statement": base["statement"],
                    "numbered_ruling": evidence_board,
                    "true_label": base["true_label"],
                    "gold_evidence_sets": base["gold_evidence_sets"],
                    "visible_evidence_indices": visible,
                    "p_action": p_action, "a_action": a_action,
                    "scout": scout, "proposer": proposer,
                    "adversary": adversary, "rebuttal": rebuttal,
                    "judge": judge, "model": args.model,
                })
                append_jsonl(output, record)
                completed.add(rollout_id)
                created += 1
                if created % 8 == 0:
                    print(f"created={created} elapsed={(time.time()-started)/3600:.2f}h", flush=True)
        print(f"claim {position}/{len(indices)} index={index} complete", flush=True)
    observed = sum(value.startswith(f"v11:{args.split}:") for value in completed)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": SCHEMA_VERSION, "split": args.split,
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "claims": len(indices), "expected_rollouts": expected,
        "observed_rollouts": observed, "complete_factorial": True,
        "p_reports_reused_from_v7": True,
        "a_reports_are_independent_of_p": True,
        "rebuttal_only_on_label_disagreement": True,
    })
    if observed != expected:
        raise RuntimeError(f"Incomplete V11 shard {observed}/{expected}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
