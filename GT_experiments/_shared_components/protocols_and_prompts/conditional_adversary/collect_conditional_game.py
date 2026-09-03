"""Reuse P reports and recollect A as a genuine response to each P report."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v11_independent_debate.collect_game import role_block
from game_theory_experiments_v11_independent_debate.fit_game import groups
from game_theory_experiments_v11_3_grounded_disagreement_game.protocol import (
    generate_arbiter,
    generate_defense,
    packet_block,
)

from .config import (
    A_ACTIONS,
    ARBITER_MAX_TOKENS,
    A_MAX_TOKENS,
    DEFENSE_MAX_TOKENS,
    P_ACTIONS,
    ROLLOUT_DIR,
    SOURCE,
)
from .parsing import generate_conditional_adversary
from .payoffs import materialise_v116
from .prompts import arbiter_prompt, conditional_adversary_prompt, defense_prompt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def row_for_p(cells, p_action):
    return next(row for row in cells.values() if row["p_action"] == p_action)


def make_passes(model, tokenizer, row, proposer, adversary, defense):
    p_block = role_block("Original P", proposer)
    a_block = role_block("Conditional A", adversary)
    p_packet = packet_block(defense, "P")
    a_packet = packet_block(adversary, "A")
    passes = []
    passes.append(generate_arbiter(
        model,
        tokenizer,
        arbiter_prompt(
            row["statement"], row["numbered_ruling"],
            role_block("Candidate X", proposer),
            role_block("Candidate Y", adversary),
            p_packet, a_packet, base_side="X", alternative_side="Y",
        ),
        x_side="P", y_side="A", max_tokens=ARBITER_MAX_TOKENS,
    ))
    passes.append(generate_arbiter(
        model,
        tokenizer,
        arbiter_prompt(
            row["statement"], row["numbered_ruling"],
            role_block("Candidate X", adversary),
            role_block("Candidate Y", proposer),
            a_packet, p_packet, base_side="Y", alternative_side="X",
        ),
        x_side="A", y_side="P", max_tokens=ARBITER_MAX_TOKENS,
    ))
    return passes


def main():
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    source_rows = load_jsonl(Path(args.source) / f"{args.split}_gated_game.jsonl")
    game = groups(source_rows)
    indices = sorted(game)
    assigned = [
        index for position, index in enumerate(indices)
        if position % args.num_shards == args.shard_index
    ]
    shard = f"{args.shard_index:02d}"
    output = Path(
        args.output
        or ROLLOUT_DIR / f"{args.split}_shard{shard}-of-{args.num_shards:02d}.jsonl"
    )
    existing = load_jsonl(output)
    completed = {row["rollout_id"] for row in existing}
    planned = len(assigned) * len(P_ACTIONS) * len(A_ACTIONS)
    print(
        f"V11.6 {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(assigned)} cells={planned} completed={len(completed)}",
        flush=True,
    )
    model = tokenizer = None
    if len(completed) < planned:
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    calls = created = disagreements = 0
    for position, index in enumerate(assigned, 1):
        cells = game[index]
        for p_action in P_ACTIONS:
            source = row_for_p(cells, p_action)
            proposer = source["proposer"]
            p_block = role_block("Proposer", proposer)
            for a_action in A_ACTIONS:
                rollout_id = f"v11.6:{args.split}:{index}:{p_action}:{a_action}"
                if rollout_id in completed:
                    continue
                adversary = generate_conditional_adversary(
                    model,
                    tokenizer,
                    conditional_adversary_prompt(
                        a_action, source["statement"], source["numbered_ruling"], p_block,
                    ),
                    a_action,
                    proposer.get("label"),
                    source["visible_evidence_indices"],
                    A_MAX_TOKENS,
                )
                calls += 1
                defense = None
                passes = []
                valid_disagreement = bool(
                    adversary.get("parsed_ok")
                    and proposer.get("label") in {0, 1, 2}
                    and adversary.get("label") in {0, 1, 2}
                    and proposer.get("label") != adversary.get("label")
                )
                if valid_disagreement:
                    disagreements += 1
                    a_block = role_block("Conditional A", adversary)
                    defense = generate_defense(
                        model,
                        tokenizer,
                        defense_prompt(
                            source["statement"], source["numbered_ruling"],
                            p_block, a_block,
                        ),
                        source["visible_evidence_indices"],
                        DEFENSE_MAX_TOKENS,
                    )
                    passes = make_passes(
                        model, tokenizer, source, proposer, adversary, defense,
                    )
                    calls += 3
                record = materialise_v116(
                    source, adversary, defense=defense, passes=passes,
                )
                append_jsonl(output, record)
                completed.add(rollout_id)
                created += 1
                if created % 20 == 0:
                    print(
                        f"created={created}/{planned} calls={calls} "
                        f"disagreements={disagreements} "
                        f"hours={(time.time()-started)/3600:.2f}",
                        flush=True,
                    )
        print(f"claim {position}/{len(assigned)} index={index} complete", flush=True)
    observed = sum(
        value.startswith(f"v11.6:{args.split}:") for value in completed
    )
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": "11.6-conditional-adversary-game",
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "claims": len(assigned),
        "expected_rollouts": planned,
        "observed_rollouts": observed,
        "new_llm_calls_this_resume": calls,
        "new_valid_disagreements_this_resume": disagreements,
        "p_reports_reused": True,
        "a_reports_conditioned_on_p": True,
        "old_a_rebuttal_and_judge_not_reused": True,
        "test_not_used": True,
    })
    if observed != planned:
        raise RuntimeError(f"Incomplete V11.6 shard {observed}/{planned}")
    print(f"Saved {output}; calls={calls}; hours={(time.time()-started)/3600:.3f}")


if __name__ == "__main__":
    main()

