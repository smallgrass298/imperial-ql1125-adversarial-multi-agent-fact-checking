"""Collect balanced counterfactual train rollouts for V4 strategy learning.

The default medium design evaluates two of four Proposer strategies per claim
and two of four Adversary strategies per proposal.  Assignment rotates
deterministically, so all 16 policy pairs receive broad coverage without the
cost of an exhaustive 4x4 evaluation on every claim.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from multiagent import common

from game_theory_experiments_v2.metrics import role_evidence_metrics

from .config import (
    ADVERSARY_STRATEGIES,
    DEFAULT_BUDGETS,
    PROPOSER_STRATEGIES,
    REPO_ROOT,
    ROLLOUT_DIR,
)
from .runtime import (
    append_jsonl,
    generate_adversary,
    generate_judge,
    generate_proposer,
    load_jsonl,
    split_path,
    write_json,
)


def rotating_subset(values, start, count):
    values = tuple(values)
    count = min(max(1, int(count)), len(values))
    return tuple(values[(start + offset) % len(values)] for offset in range(count))


def selected_pairs(index, p_per_claim, a_per_proposal):
    p_values = rotating_subset(PROPOSER_STRATEGIES, index, p_per_claim)
    pairs = []
    for p_offset, p_strategy in enumerate(p_values):
        # Decouple A rotation from the within-block P rotation.  Using the raw
        # claim index for both creates a hidden correlation and permanently
        # misses four of the 16 policy pairs.
        block = index // len(PROPOSER_STRATEGIES)
        a_start = block + 2 * p_offset
        for a_strategy in rotating_subset(
            ADVERSARY_STRATEGIES, a_start, a_per_proposal
        ):
            pairs.append((p_strategy, a_strategy))
    return pairs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid"), default="train")
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--p-per-claim", type=int, default=2)
    parser.add_argument("--a-per-proposal", type=int, default=2)
    parser.add_argument(
        "--output",
        default=str(ROLLOUT_DIR / "train_medium_rollouts.jsonl"),
    )
    parser.add_argument("--max-tok-proposer", type=int, default=DEFAULT_BUDGETS.proposer)
    parser.add_argument("--max-tok-adversary", type=int, default=DEFAULT_BUDGETS.adversary)
    parser.add_argument("--max-tok-judge", type=int, default=DEFAULT_BUDGETS.judge)
    return parser.parse_args()


def main():
    args = parse_args()
    path = Path(args.output)
    rows = common.load_test_data(str(split_path(REPO_ROOT, args.split)))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    existing = load_jsonl(path)
    completed = {record["rollout_id"] for record in existing}
    print(
        f"split={args.split} claims={len(rows)} existing_rollouts={len(existing)} "
        f"p_per_claim={args.p_per_claim} a_per_proposal={args.a_per_proposal}"
    )
    model, tokenizer = common.load_model(args.model)
    start = time.time()
    new_count = 0
    for index, row in enumerate(rows):
        pairs = selected_pairs(
            index, args.p_per_claim, args.a_per_proposal
        )
        p_cache = {}
        for p_strategy, a_strategy in pairs:
            rollout_id = f"{args.split}:{index}:{p_strategy}:{a_strategy}"
            if rollout_id in completed:
                continue
            if p_strategy not in p_cache:
                proposer = generate_proposer(
                    model,
                    tokenizer,
                    row,
                    p_strategy,
                    args.max_tok_proposer,
                )
                proposer.update(
                    role_evidence_metrics(
                        proposer, row["gold_sets"], row["kept_indices"]
                    )
                )
                p_cache[p_strategy] = proposer
            proposer = p_cache[p_strategy]
            adversary = generate_adversary(
                model,
                tokenizer,
                row,
                proposer,
                a_strategy,
                args.max_tok_adversary,
            )
            adversary.update(
                role_evidence_metrics(
                    adversary, row["gold_sets"], row["kept_indices"]
                )
            )
            judge = generate_judge(
                model,
                tokenizer,
                row,
                proposer,
                adversary,
                args.max_tok_judge,
            )
            record = {
                "rollout_id": rollout_id,
                "split": args.split,
                "index": index,
                "article_id": row["article_id"],
                "statement": row["statement"],
                "numbered_ruling": row["numbered_ruling"],
                "true_label": row["label"],
                "gold_evidence_sets": [
                    sorted(value) for value in row["gold_sets"]
                ],
                "visible_evidence_indices": sorted(row["kept_indices"]),
                "p_strategy": p_strategy,
                "a_strategy": a_strategy,
                "proposer": proposer,
                "adversary": adversary,
                "judge_assessment": judge,
                "model": args.model,
            }
            append_jsonl(path, record)
            completed.add(rollout_id)
            new_count += 1
            if new_count % 20 == 0:
                elapsed = time.time() - start
                print(
                    f"new_rollouts={new_count} total_complete={len(completed)} "
                    f"elapsed={elapsed / 60:.1f}m"
                )
        print(
            f"claim {index + 1}/{len(rows)} complete | "
            f"rollouts={len(completed)}"
        )
    write_json(
        path.with_suffix(".manifest.json"),
        {
            "split": args.split,
            "claims": len(rows),
            "rollouts": len(completed),
            "new_rollouts": new_count,
            "p_per_claim": args.p_per_claim,
            "a_per_proposal": args.a_per_proposal,
            "model": args.model,
            "budgets": {
                "proposer": args.max_tok_proposer,
                "adversary": args.max_tok_adversary,
                "judge": args.max_tok_judge,
            },
        },
    )
    print(f"Saved rollouts: {path}")


if __name__ == "__main__":
    main()
