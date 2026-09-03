"""Reuse V11.2 P/A reports and recollect only grounded disagreement packets."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v11_independent_debate.collect_game import role_block

from .config import (
    ARBITER_MAX_TOKENS,
    CHALLENGE_MAX_TOKENS,
    DEFENSE_MAX_TOKENS,
    ROLLOUT_DIR,
    SOURCE,
)
from .prompts import arbiter_prompt, challenge_prompt, defense_prompt
from .protocol import (
    generate_arbiter,
    generate_challenge,
    generate_defense,
    materialise_v113,
    packet_block,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    rows = load_jsonl(Path(args.source) / f"{args.split}_game.jsonl")
    indices = sorted({int(row["index"]) for row in rows})
    assigned = {
        index for position, index in enumerate(indices)
        if position % args.num_shards == args.shard_index
    }
    rows = [row for row in rows if int(row["index"]) in assigned]
    shard = f"{args.shard_index:02d}"
    output = Path(args.output or ROLLOUT_DIR / f"{args.split}_shard{shard}-of-{args.num_shards:02d}.jsonl")
    existing = load_jsonl(output)
    completed = {row["source_rollout_id"] for row in existing}
    remaining = [row for row in rows if row["rollout_id"] not in completed]
    disagreements = [
        row for row in remaining
        if row["proposer"].get("label") != row["adversary"].get("label")
    ]
    print(
        f"V11.3 {args.split} shard={args.shard_index}/{args.num_shards} "
        f"cells={len(rows)} remaining={len(remaining)} "
        f"disagreements={len(disagreements)} planned_calls={4 * len(disagreements)}",
        flush=True,
    )
    model = tokenizer = None
    if disagreements:
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    calls = 0
    for position, row in enumerate(remaining, 1):
        proposer, adversary = row["proposer"], row["adversary"]
        disagree = proposer.get("label") != adversary.get("label")
        defense = challenge = None
        passes = []
        if disagree:
            visible = row["visible_evidence_indices"]
            p_block = role_block("Original P", proposer)
            a_block = role_block("Original A", adversary)
            defense = generate_defense(
                model, tokenizer,
                defense_prompt(row["statement"], row["numbered_ruling"], p_block, a_block),
                visible, DEFENSE_MAX_TOKENS,
            )
            challenge = generate_challenge(
                model, tokenizer,
                challenge_prompt(row["statement"], row["numbered_ruling"], p_block, a_block),
                visible, CHALLENGE_MAX_TOKENS,
            )
            p_packet = packet_block(defense, "P")
            a_packet = packet_block(challenge, "A")
            p_as_x = role_block("Candidate X", proposer)
            a_as_y = role_block("Candidate Y", adversary)
            passes.append(generate_arbiter(
                model, tokenizer,
                arbiter_prompt(
                    row["statement"], row["numbered_ruling"], p_as_x, a_as_y,
                    p_packet, a_packet, base_side="X", alternative_side="Y",
                ),
                x_side="P", y_side="A", max_tokens=ARBITER_MAX_TOKENS,
            ))
            a_as_x = role_block("Candidate X", adversary)
            p_as_y = role_block("Candidate Y", proposer)
            passes.append(generate_arbiter(
                model, tokenizer,
                arbiter_prompt(
                    row["statement"], row["numbered_ruling"], a_as_x, p_as_y,
                    a_packet, p_packet, base_side="Y", alternative_side="X",
                ),
                x_side="A", y_side="P", max_tokens=ARBITER_MAX_TOKENS,
            ))
            calls += 4
        append_jsonl(output, materialise_v113(row, defense, challenge, passes))
        if position % 20 == 0:
            print(f"completed={position}/{len(remaining)} calls={calls}", flush=True)
    observed = len(load_jsonl(output))
    write_json(output.with_suffix(".manifest.json"), {
        "split": args.split, "num_shards": args.num_shards,
        "shard_index": args.shard_index, "expected_cells": len(rows),
        "observed_cells": observed, "new_llm_calls": calls,
        "p_a_scout_reused": True, "old_rebuttal_and_judge_not_reused": True,
        "test_not_used": True,
    })
    if observed != len(rows):
        raise RuntimeError(f"Incomplete V11.3 shard {observed}/{len(rows)}")
    print(f"Saved {output}; calls={calls}; hours={(time.time()-started)/3600:.3f}")


if __name__ == "__main__":
    main()
