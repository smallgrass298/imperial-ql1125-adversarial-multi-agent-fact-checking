"""Fit the V4 linear Judge and contextual P/A value routers."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from game_theory_experiments_v2.metrics import class_balance_weights

from .config import (
    ADVERSARY_STRATEGIES,
    ARTIFACT_DIR,
    PROPOSER_STRATEGIES,
    ROLLOUT_DIR,
)
from .features import (
    adversary_context,
    linear_report_features,
    proposer_context,
)
from .linear_judge import LinearJudge
from .rewards import gold_report_quality, materialise_outcome
from .router import StrategyValueRouter
from .runtime import load_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollouts",
        default=str(ROLLOUT_DIR / "train_medium_rollouts.jsonl"),
    )
    parser.add_argument("--output-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--router-alpha", type=float, default=8.0)
    parser.add_argument("--max-features", type=int, default=7000)
    return parser.parse_args()


def class_weights_from_rollouts(rollouts):
    labels = {}
    for row in rollouts:
        labels[(row["article_id"], row["index"])] = row["true_label"]
    return class_balance_weights(labels.values())


def balance_weights(values):
    counts = Counter(values)
    minimum = min(counts.values()) if counts else 1
    return {value: minimum / count for value, count in counts.items()}


def prepare_judge_rows(rollouts):
    feature_rows = []
    targets = []
    decision_rows = []
    for rollout in rollouts:
        assessment = rollout["judge_assessment"]
        p_features = linear_report_features(
            rollout["proposer"], assessment["scores"]["P"]
        )
        a_features = linear_report_features(
            rollout["adversary"], assessment["scores"]["A"]
        )
        feature_rows.extend((p_features, a_features))
        targets.extend(
            (
                gold_report_quality(
                    rollout["proposer"],
                    rollout["true_label"],
                    rollout["gold_evidence_sets"],
                ),
                gold_report_quality(
                    rollout["adversary"],
                    rollout["true_label"],
                    rollout["gold_evidence_sets"],
                ),
            )
        )
        decision_rows.append(
            {
                "rollout": rollout,
                "proposer": rollout["proposer"],
                "adversary": rollout["adversary"],
                "assessment": assessment,
                "p_features": p_features,
                "a_features": a_features,
                "true_label": rollout["true_label"],
            }
        )
    return feature_rows, targets, decision_rows


def empirical_payoff_tables(materialised):
    grouped = defaultdict(lambda: {"p": [], "a": [], "shared": []})
    for row in materialised:
        key = (row["p_strategy"], row["a_strategy"])
        linear = row["outcome"]["payoffs"]["linear"]
        grouped[key]["p"].append(linear["proposer_utility"])
        grouped[key]["a"].append(linear["adversary_utility"])
        grouped[key]["shared"].append(linear["shared"])
    table = {}
    for p_strategy in PROPOSER_STRATEGIES:
        table[p_strategy] = {}
        for a_strategy in ADVERSARY_STRATEGIES:
            cell = grouped[(p_strategy, a_strategy)]
            table[p_strategy][a_strategy] = {
                "n": len(cell["p"]),
                "proposer_utility": (
                    float(np.mean(cell["p"])) if cell["p"] else None
                ),
                "adversary_utility": (
                    float(np.mean(cell["a"])) if cell["a"] else None
                ),
                "shared": (
                    float(np.mean(cell["shared"]))
                    if cell["shared"]
                    else None
                ),
            }
    pure_nash = []
    complete = all(
        table[p][a]["n"] > 0
        for p in PROPOSER_STRATEGIES
        for a in ADVERSARY_STRATEGIES
    )
    if complete:
        for p in PROPOSER_STRATEGIES:
            for a in ADVERSARY_STRATEGIES:
                cell = table[p][a]
                p_best = max(
                    table[other_p][a]["proposer_utility"]
                    for other_p in PROPOSER_STRATEGIES
                )
                a_best = max(
                    table[p][other_a]["adversary_utility"]
                    for other_a in ADVERSARY_STRATEGIES
                )
                p_regret = p_best - cell["proposer_utility"]
                a_regret = a_best - cell["adversary_utility"]
                if p_regret <= 1e-9 and a_regret <= 1e-9:
                    pure_nash.append(
                        {
                            "p_strategy": p,
                            "a_strategy": a,
                            "proposer_utility": cell["proposer_utility"],
                            "adversary_utility": cell["adversary_utility"],
                            "shared": cell["shared"],
                        }
                    )
    social = None
    observed_cells = [
        {
            "p_strategy": p,
            "a_strategy": a,
            **table[p][a],
        }
        for p in PROPOSER_STRATEGIES
        for a in ADVERSARY_STRATEGIES
        if table[p][a]["n"] > 0
    ]
    if observed_cells:
        social = max(
            observed_cells,
            key=lambda cell: (
                cell["shared"],
                cell["proposer_utility"] + cell["adversary_utility"],
            ),
        )
    return {
        "cells": table,
        "all_cells_observed": complete,
        "pure_nash_equilibria": pure_nash,
        "system_welfare_optimum": social,
        "note": (
            "This is an empirical restricted-policy game. Sparse balanced "
            "coverage estimates different cells on different claim subsets."
        ),
    }


def main():
    args = parse_args()
    rollouts = load_jsonl(args.rollouts)
    if not rollouts:
        raise FileNotFoundError(f"No rollouts in {args.rollouts}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_rows, targets, decision_rows = prepare_judge_rows(rollouts)
    judge = LinearJudge().fit_weights(feature_rows, targets)
    judge.tune_threshold(decision_rows)
    judge_path = output_dir / "linear_judge.json"
    judge.save(judge_path)

    class_weights = class_weights_from_rollouts(rollouts)
    materialised = []
    for row in decision_rows:
        rollout = row["rollout"]
        decision = judge.decide(
            row["proposer"],
            row["adversary"],
            row["assessment"],
            row["p_features"],
            row["a_features"],
        )
        outcome = materialise_outcome(
            rollout,
            decision,
            class_weight=class_weights[rollout["true_label"]],
        )
        materialised.append(
            {
                "rollout_id": rollout["rollout_id"],
                "article_id": rollout["article_id"],
                "index": rollout["index"],
                "statement": rollout["statement"],
                "numbered_ruling": rollout["numbered_ruling"],
                "true_label": rollout["true_label"],
                "p_strategy": rollout["p_strategy"],
                "a_strategy": rollout["a_strategy"],
                "proposer": rollout["proposer"],
                "adversary": rollout["adversary"],
                "judge_assessment": rollout["judge_assessment"],
                "p_features": row["p_features"],
                "a_features": row["a_features"],
                "decision": decision,
                "outcome": outcome,
            }
        )

    # The Adversary moves second.  For each sampled Proposer report, its
    # training target anticipates the sampled Adversary response with the
    # highest Adversary utility (empirical backward induction).
    by_proposal = defaultdict(list)
    for row in materialised:
        key = (
            row["article_id"],
            row["index"],
            row["p_strategy"],
            row["proposer"]["raw_output"],
        )
        by_proposal[key].append(row)

    label_balance = balance_weights(
        [row["true_label"] for row in materialised]
    )
    p_examples = []
    for values in by_proposal.values():
        response = max(
            values,
            key=lambda row: row["outcome"]["payoffs"]["linear"][
                "adversary_utility"
            ],
        )
        p_examples.append(
            {
                "context": proposer_context(
                    response["statement"], response["numbered_ruling"]
                ),
                "strategy": response["p_strategy"],
                "target": response["outcome"]["payoffs"]["linear"][
                    "proposer_utility"
                ],
                "weight": label_balance[response["true_label"]],
            }
        )

    opportunity = [
        row["proposer"]["label"] == row["true_label"]
        for row in materialised
    ]
    opportunity_balance = balance_weights(opportunity)
    a_examples = [
        {
            "context": adversary_context(
                row["statement"], row["numbered_ruling"], row["proposer"]
            ),
            "strategy": row["a_strategy"],
            "target": row["outcome"]["payoffs"]["linear"][
                "adversary_utility"
            ],
            "weight": opportunity_balance[
                row["proposer"]["label"] == row["true_label"]
            ],
        }
        for row in materialised
    ]

    p_router = StrategyValueRouter(
        PROPOSER_STRATEGIES,
        max_features=args.max_features,
        alpha=args.router_alpha,
    ).fit(p_examples)
    a_router = StrategyValueRouter(
        ADVERSARY_STRATEGIES,
        max_features=args.max_features,
        alpha=args.router_alpha,
    ).fit(a_examples)
    p_router.save(output_dir / "proposer_router.joblib")
    a_router.save(output_dir / "adversary_router.joblib")

    game = empirical_payoff_tables(materialised)
    summary = {
        "n_rollouts": len(rollouts),
        "n_proposer_examples": len(p_examples),
        "n_adversary_examples": len(a_examples),
        "class_weights": class_weights,
        "opportunity_weights": {
            str(key): value
            for key, value in opportunity_balance.items()
        },
        "linear_judge": {
            "weights": judge.weights,
            "threshold": judge.threshold,
            "fit_summary": judge.fit_summary,
        },
        "proposer_router": p_router.training_summary,
        "adversary_router": a_router.training_summary,
        "empirical_game": game,
    }
    write_json(output_dir / "training_summary.json", summary)
    write_json(output_dir / "materialised_training_rows.json", materialised)
    print(json.dumps(summary, indent=2))
    print(f"Saved artifacts: {output_dir}")


if __name__ == "__main__":
    main()
