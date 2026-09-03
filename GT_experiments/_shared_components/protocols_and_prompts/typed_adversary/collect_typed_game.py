"""Reuse P and collect functionally separated typed A reports."""

from __future__ import annotations

import argparse
import time
from collections import Counter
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
from game_theory_experiments_v11_6_conditional_adversary.prompts import (
    arbiter_prompt,
    defense_prompt,
)

from .config import (
    A_ACTIONS,
    A_MAX_TOKENS,
    ARBITER_MAX_TOKENS,
    DEFENSE_MAX_TOKENS,
    P_ACTIONS,
    RETRY_MAX_TOKENS,
    ROLLOUT_DIR,
    SOURCE,
)
from .parsing import generate_with_retry
from .payoffs import materialise_v117
from .prompts import adversary_prompt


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
    candidates = [row for row in cells.values() if row["p_action"] == p_action]
    if not candidates:
        raise RuntimeError(f"Missing reusable P report for {p_action}")
    signatures = {
        (
            row["proposer"].get("label"),
            tuple(row["proposer"].get("evidence", [])),
            row["proposer"].get("reason", ""),
        )
        for row in candidates
    }
    if len(signatures) != 1:
        raise RuntimeError(f"Source cells disagree about reusable {p_action} report")
    return candidates[0]


def make_passes(model, tokenizer, row, proposer, adversary, defense):
    p_packet = packet_block(defense, "P")
    a_packet = packet_block(adversary, "A")
    specifications = (
        (role_block("Candidate X", proposer), role_block("Candidate Y", adversary),
         p_packet, a_packet, "X", "Y", "P", "A"),
        (role_block("Candidate X", adversary), role_block("Candidate Y", proposer),
         a_packet, p_packet, "Y", "X", "A", "P"),
    )
    output = []
    for x_block, y_block, x_packet, y_packet, base, alternative, x_side, y_side in specifications:
        output.append(generate_arbiter(
            model,
            tokenizer,
            arbiter_prompt(
                row["statement"], row["numbered_ruling"], x_block, y_block,
                x_packet, y_packet, base_side=base, alternative_side=alternative,
            ),
            x_side=x_side,
            y_side=y_side,
            max_tokens=ARBITER_MAX_TOKENS,
        ))
    return output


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
        f"V11.7 {args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(assigned)} cells={planned} completed={len(completed)}",
        flush=True,
    )
    model = tokenizer = None
    if len(completed) < planned:
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    created = calls = retries = fallbacks = disagreements = 0
    responses = Counter()
    failures = Counter()
    for position, index in enumerate(assigned, 1):
        cells = game[index]
        for p_action in P_ACTIONS:
            source = row_for_p(cells, p_action)
            proposer = source["proposer"]
            p_block = role_block("Proposer", proposer)
            for a_action in A_ACTIONS:
                rollout_id = f"v11.7:{args.split}:{index}:{p_action}:{a_action}"
                if rollout_id in completed:
                    continue
                adversary = generate_with_retry(
                    model,
                    tokenizer,
                    adversary_prompt(
                        a_action, source["statement"], source["numbered_ruling"], p_block,
                    ),
                    a_action,
                    proposer,
                    source["visible_evidence_indices"],
                    A_MAX_TOKENS,
                    RETRY_MAX_TOKENS,
                )
                calls += int(adversary.get("attempts", 1))
                retries += int(bool(adversary.get("retry_called")))
                fallbacks += int(bool(adversary.get("protocol_fallback")))
                responses[adversary.get("response", "UNKNOWN")] += 1
                failures.update(adversary.get("protocol_failure_reasons", []))
                defense = None
                passes = []
                disagreement = bool(
                    adversary.get("parsed_ok")
                    and proposer.get("label") in {0, 1, 2}
                    and adversary.get("label") in {0, 1, 2}
                    and proposer.get("label") != adversary.get("label")
                )
                if disagreement:
                    disagreements += 1
                    defense = generate_defense(
                        model,
                        tokenizer,
                        defense_prompt(
                            source["statement"], source["numbered_ruling"],
                            p_block, role_block("Typed conditional A", adversary),
                        ),
                        source["visible_evidence_indices"],
                        DEFENSE_MAX_TOKENS,
                    )
                    passes = make_passes(
                        model, tokenizer, source, proposer, adversary, defense,
                    )
                    calls += 3
                record = materialise_v117(
                    source, adversary, defense=defense, passes=passes,
                )
                append_jsonl(output, record)
                completed.add(record["rollout_id"])
                created += 1
                if created % 20 == 0:
                    print(
                        f"created={created}/{planned} calls={calls} retries={retries} "
                        f"fallbacks={fallbacks} disagreements={disagreements} "
                        f"hours={(time.time()-started)/3600:.2f}",
                        flush=True,
                    )
        print(f"claim {position}/{len(assigned)} index={index} complete", flush=True)
    observed = sum(value.startswith(f"v11.7:{args.split}:") for value in completed)
    write_json(output.with_suffix(".manifest.json"), {
        "schema_version": "11.7-typed-conditional-adversary",
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "claims": len(assigned),
        "expected_rollouts": planned,
        "observed_rollouts": observed,
        "new_llm_calls_this_resume": calls,
        "new_retries_this_resume": retries,
        "new_protocol_fallbacks_this_resume": fallbacks,
        "new_valid_disagreements_this_resume": disagreements,
        "new_response_counts_this_resume": dict(responses),
        "new_failure_counts_this_resume": dict(failures),
        "p_reports_reused": True,
        "typed_a_reports_regenerated": True,
        "test_not_used": True,
    })
    if observed != planned:
        raise RuntimeError(f"Incomplete V11.7 shard {observed}/{planned}")
    print(f"Saved {output}; calls={calls}; hours={(time.time()-started)/3600:.3f}")


if __name__ == "__main__":
    main()
