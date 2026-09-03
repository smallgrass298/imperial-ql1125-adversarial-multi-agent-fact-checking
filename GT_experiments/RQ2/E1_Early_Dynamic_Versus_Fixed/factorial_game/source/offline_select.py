"""Select payoff, Judge, feature, and Router variants on full validation data."""

from __future__ import annotations

import argparse
import itertools
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

from game_theory_experiments_v2.metrics import (
    class_balance_weights,
    role_evidence_metrics,
)

from .config import (
    ADVERSARY_STRATEGIES,
    ARTIFACT_DIR,
    FEATURE_MODES,
    JUDGE_TARGETS,
    PAYOFF_CANDIDATES,
    PROPOSER_STRATEGIES,
)
from .features import (
    adversary_context,
    context_key,
    proposer_context,
    report_features,
    structural_feature_dict,
)
from .judge import (
    LinearReportScorer,
    PairwiseReportSelector,
    decide,
    report_target,
)
from .metrics import evaluate
from .outcomes import materialise
from .router import PairwiseStrategyRouter, StrategyRouter
from .runtime import load_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        default="game_theory_experiments_v5_full/rollouts/train_full.jsonl",
    )
    parser.add_argument(
        "--valid",
        default="game_theory_experiments_v5_full/rollouts/valid_full.jsonl",
    )
    parser.add_argument("--output-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--embedding-cache", default=None)
    parser.add_argument("--max-features", type=int, default=12000)
    parser.add_argument("--max-configs", type=int, default=None)
    return parser.parse_args()


def unique_claim_labels(records):
    values = {}
    for row in records:
        values[int(row["index"])] = int(row["true_label"])
    return values


def ensure_metrics(records):
    for row in records:
        gold = [set(value) for value in row["gold_evidence_sets"]]
        visible = row["visible_evidence_indices"]
        for name in ("proposer", "adversary", "blind_judge"):
            role = row[name]
            if "evidence_precision" not in role:
                role.update(role_evidence_metrics(role, gold, visible))


def fit_scorer(records, target_weights):
    feature_rows = []
    targets = []
    for row in records:
        scores = row["pair_judge"]["scores"]
        gold_sets = [set(value) for value in row["gold_evidence_sets"]]
        for key, score_key in (
            ("proposer", "P"),
            ("adversary", "A"),
            ("blind_judge", "B"),
        ):
            role = row[key]
            feature_rows.append(report_features(role, scores[score_key]))
            targets.append(
                report_target(
                    role,
                    row["true_label"],
                    gold_sets,
                    target_weights,
                )
            )
    return LinearReportScorer().fit(feature_rows, targets)


def fit_pairwise_selector(records, target_weights):
    rows = []
    for row in records:
        scores = row["pair_judge"]["scores"]
        gold_sets = [set(value) for value in row["gold_evidence_sets"]]
        rows.append(
            {
                "p_features": report_features(row["proposer"], scores["P"]),
                "a_features": report_features(row["adversary"], scores["A"]),
                "p_target": report_target(
                    row["proposer"],
                    row["true_label"],
                    gold_sets,
                    target_weights,
                ),
                "a_target": report_target(
                    row["adversary"],
                    row["true_label"],
                    gold_sets,
                    target_weights,
                ),
            }
        )
    return PairwiseReportSelector().fit(rows)


def materialise_records(
    records, scorer, selector, rule, threshold, weights
):
    class_weights = class_balance_weights(unique_claim_labels(records).values())
    output = []
    for row in records:
        decision = decide(
            row,
            scorer,
            rule=rule,
            threshold=threshold,
            pairwise_selector=selector,
        )
        outcome = materialise(
            row,
            decision,
            class_weight=class_weights[row["true_label"]],
            weights=weights,
        )
        output.append({**row, "outcome": outcome})
    return output


def balance(values):
    counts = Counter(values)
    minimum = min(counts.values()) if counts else 1
    return {value: minimum / count for value, count in counts.items()}


def embedding_for(cache, context):
    if cache is None:
        return None
    value = cache.get(context_key(context))
    if value is None:
        raise KeyError(f"Embedding missing for context {context_key(context)}")
    return np.asarray(value, dtype=float)


def training_examples(materialised, embedding_cache=None):
    labels = unique_claim_labels(materialised)
    label_weights = balance(labels.values())
    by_proposal = defaultdict(list)
    for row in materialised:
        by_proposal[(row["index"], row["p_strategy"])].append(row)

    p_examples = []
    for (index, p_strategy), rows in sorted(by_proposal.items()):
        # Complete best response: all four A strategies are present.
        response = max(
            rows,
            key=lambda row: row["outcome"]["payoffs"]["linear"][
                "adversary_utility"
            ],
        )
        context = proposer_context(
            response["statement"], response["numbered_ruling"]
        )
        example = {
            "group": str(index),
            "context": context,
            "features": structural_feature_dict(
                response["statement"], response["numbered_ruling"]
            ),
            "strategy": p_strategy,
            "target": response["outcome"]["payoffs"]["linear"][
                "proposer_utility"
            ],
            "weight": label_weights[response["true_label"]],
        }
        embedded = embedding_for(embedding_cache, context)
        if embedded is not None:
            example["embedding"] = embedded
        p_examples.append(example)

    opportunities = [
        row["proposer"]["label"] == row["true_label"]
        for row in materialised
    ]
    opportunity_weights = balance(opportunities)
    a_examples = []
    for row in materialised:
        context = adversary_context(
            row["statement"], row["numbered_ruling"], row["proposer"]
        )
        example = {
            "group": f"{row['index']}:{row['p_strategy']}",
            "context": context,
            "features": structural_feature_dict(
                row["statement"], row["numbered_ruling"], row["proposer"]
            ),
            "strategy": row["a_strategy"],
            "target": row["outcome"]["payoffs"]["linear"][
                "adversary_utility"
            ],
            "weight": opportunity_weights[
                row["proposer"]["label"] == row["true_label"]
            ],
        }
        embedded = embedding_for(embedding_cache, context)
        if embedded is not None:
            example["embedding"] = embedded
        a_examples.append(example)
    return p_examples, a_examples


def fit_router(strategies, examples, mode, feature_mode, max_features):
    if mode == "pairwise":
        return PairwiseStrategyRouter(
            strategies,
            feature_mode=feature_mode,
            max_features=max_features,
        ).fit(examples)
    return StrategyRouter(
        strategies,
        mode=mode,
        feature_mode=feature_mode,
        max_features=max_features,
    ).fit(examples)


def simulate(
    materialised,
    p_router,
    a_router,
    embedding_cache=None,
):
    by_claim = defaultdict(dict)
    for row in materialised:
        by_claim[int(row["index"])][
            (row["p_strategy"], row["a_strategy"])
        ] = row
    selected = []
    for index, pairs in sorted(by_claim.items()):
        first = next(iter(pairs.values()))
        p_context = proposer_context(
            first["statement"], first["numbered_ruling"]
        )
        p_features = structural_feature_dict(
            first["statement"], first["numbered_ruling"]
        )
        p_strategy, p_values = p_router.choose(
            p_context,
            p_features,
            embedding_for(embedding_cache, p_context),
        )
        p_row = pairs[(p_strategy, ADVERSARY_STRATEGIES[0])]
        proposer = p_row["proposer"]
        a_context = adversary_context(
            first["statement"], first["numbered_ruling"], proposer
        )
        a_features = structural_feature_dict(
            first["statement"], first["numbered_ruling"], proposer
        )
        a_strategy, a_values = a_router.choose(
            a_context,
            a_features,
            embedding_for(embedding_cache, a_context),
        )
        row = dict(pairs[(p_strategy, a_strategy)])
        row["p_strategy_values"] = p_values
        row["a_strategy_values"] = a_values
        selected.append(row)
    return selected


def empirical_game(materialised):
    grouped = defaultdict(lambda: {"p": [], "a": [], "g": []})
    for row in materialised:
        values = row["outcome"]["payoffs"]["linear"]
        cell = grouped[(row["p_strategy"], row["a_strategy"])]
        cell["p"].append(values["proposer_utility"])
        cell["a"].append(values["adversary_utility"])
        cell["g"].append(values["shared"])
    cells = {}
    for p in PROPOSER_STRATEGIES:
        cells[p] = {}
        for a in ADVERSARY_STRATEGIES:
            value = grouped[(p, a)]
            cells[p][a] = {
                "n": len(value["p"]),
                "p": float(np.mean(value["p"])),
                "a": float(np.mean(value["a"])),
                "shared": float(np.mean(value["g"])),
            }
    nash = []
    for p in PROPOSER_STRATEGIES:
        for a in ADVERSARY_STRATEGIES:
            cell = cells[p][a]
            if (
                cell["p"] >= max(cells[other][a]["p"] for other in PROPOSER_STRATEGIES) - 1e-12
                and cell["a"] >= max(cells[p][other]["a"] for other in ADVERSARY_STRATEGIES) - 1e-12
            ):
                nash.append({"p_strategy": p, "a_strategy": a, **cell})
    return {"cells": cells, "pure_nash": nash}


def fixed_and_oracle(materialised):
    by_claim = defaultdict(dict)
    for row in materialised:
        by_claim[row["index"]][
            (row["p_strategy"], row["a_strategy"])
        ] = row
    fixed = []
    for pair in itertools.product(PROPOSER_STRATEGIES, ADVERSARY_STRATEGIES):
        selected = [values[pair] for values in by_claim.values()]
        fixed.append(
            {
                "p_strategy": pair[0],
                "a_strategy": pair[1],
                **evaluate(selected),
            }
        )
    best_fixed = max(
        fixed,
        key=lambda row: (
            row["accuracy"],
            row["macro_f1"],
            row["evidence_f1"],
        ),
    )
    oracle = []
    for values in by_claim.values():
        oracle.append(
            max(
                values.values(),
                key=lambda row: (
                    row["outcome"]["final"]["label"] == row["true_label"],
                    row["outcome"]["fever_ok"],
                    0.0
                    if np.isnan(row["outcome"]["final"]["evidence_f1"])
                    else row["outcome"]["final"]["evidence_f1"],
                ),
            )
        )
    return {"best_fixed": best_fixed, "oracle": evaluate(oracle)}


def rule_grid():
    yield "pa_only", 0.0
    yield "three_way", 0.0
    yield "selector_pa", 0.0
    for threshold in (0.03, 0.05, 0.10):
        yield "blind_close", threshold
        yield "pair_close", threshold
        yield "selector_blind", threshold
        yield "selector_pair", threshold


def main():
    args = parse_args()
    train = load_jsonl(args.train)
    valid = load_jsonl(args.valid)
    if not train or not valid:
        raise FileNotFoundError("Both complete train and validation rollouts are required")
    ensure_metrics(train)
    ensure_metrics(valid)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_cache = (
        joblib.load(args.embedding_cache) if args.embedding_cache else None
    )
    feature_modes = list(FEATURE_MODES[:2])
    if embedding_cache is not None:
        feature_modes.append("tfidf_structured_embedding")

    scorers = {
        name: fit_scorer(train, weights)
        for name, weights in JUDGE_TARGETS.items()
    }
    selectors = {
        name: fit_pairwise_selector(train, weights)
        for name, weights in JUDGE_TARGETS.items()
    }
    leaderboard = []
    best = None
    configuration_index = 0

    def evaluate_configuration(
        judge_target,
        rule,
        threshold,
        payoff_name,
        router_mode,
        feature_mode,
        stage,
    ):
        nonlocal best, configuration_index
        if args.max_configs and configuration_index >= args.max_configs:
            return None
        configuration_index += 1
        scorer = scorers[judge_target]
        selector = selectors[judge_target]
        weights = PAYOFF_CANDIDATES[payoff_name]
        train_rows = materialise_records(
            train, scorer, selector, rule, threshold, weights
        )
        valid_rows = materialise_records(
            valid, scorer, selector, rule, threshold, weights
        )
        p_examples, a_examples = training_examples(
            train_rows, embedding_cache
        )
        p_router = fit_router(
            PROPOSER_STRATEGIES,
            p_examples,
            router_mode,
            feature_mode,
            args.max_features,
        )
        a_router = fit_router(
            ADVERSARY_STRATEGIES,
            a_examples,
            router_mode,
            feature_mode,
            args.max_features,
        )
        selected = simulate(
            valid_rows, p_router, a_router, embedding_cache
        )
        metrics = evaluate(selected)
        config = {
            "judge_target": judge_target,
            "decision_rule": rule,
            "threshold": threshold,
            "payoff": payoff_name,
            "router_mode": router_mode,
            "feature_mode": feature_mode,
        }
        result = {"stage": stage, "config": config, "metrics": metrics}
        leaderboard.append(result)
        score = (
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["evidence_f1"],
        )
        if best is None or score > best["score"]:
            diagnostics = fixed_and_oracle(valid_rows)
            best = {
                "score": score,
                "config": config,
                "metrics": metrics,
                "p_router": p_router,
                "a_router": a_router,
                "scorer": scorer,
                "selector": selector,
                "selected": selected,
                "game": empirical_game(train_rows),
                "diagnostics": diagnostics,
            }
        print(
            f"[{configuration_index} {stage}] {config} "
            f"acc={metrics['accuracy']:.4f} macro={metrics['macro_f1']:.4f} "
            f"evf1={metrics['evidence_f1']:.4f}"
        )
        return result

    # Stage 1 compares all Judge/payoff mechanisms using the same strong,
    # inexpensive Router.  This prevents hundreds of repeated TF-IDF fits.
    screening = []
    for judge_target, (rule, threshold), payoff_name in itertools.product(
        scorers,
        tuple(rule_grid()),
        PAYOFF_CANDIDATES,
    ):
        result = evaluate_configuration(
            judge_target,
            rule,
            threshold,
            payoff_name,
            "relative",
            "tfidf_structured",
            "mechanism_screen",
        )
        if result is not None:
            screening.append(result)

    screening.sort(
        key=lambda row: (
            row["metrics"]["accuracy"],
            row["metrics"]["macro_f1"],
            row["metrics"]["evidence_f1"],
        ),
        reverse=True,
    )

    # Stage 2 applies every Router and feature family to the eight best
    # mechanisms from Stage 1.  Thus all requested improvements are compared,
    # while clearly weak mechanisms do not cause repeated expensive fits.
    top_mechanisms = screening[:8]
    for candidate in top_mechanisms:
        mechanism = candidate["config"]
        for router_mode, feature_mode in itertools.product(
            ("absolute", "relative", "pairwise"),
            feature_modes,
        ):
            evaluate_configuration(
                mechanism["judge_target"],
                mechanism["decision_rule"],
                mechanism["threshold"],
                mechanism["payoff"],
                router_mode,
                feature_mode,
                "router_feature_refinement",
            )

    leaderboard.sort(
        key=lambda row: (
            row["metrics"]["accuracy"],
            row["metrics"]["macro_f1"],
            row["metrics"]["evidence_f1"],
        ),
        reverse=True,
    )
    best["p_router"].save(output_dir / "proposer_router.joblib")
    best["a_router"].save(output_dir / "adversary_router.joblib")
    joblib.dump(
        best["selector"], output_dir / "pairwise_report_selector.joblib"
    )
    write_json(
        output_dir / "linear_report_scorer.json",
        {
            "weights": best["scorer"].weights,
            "fit_summary": best["scorer"].fit_summary,
        },
    )
    write_json(output_dir / "selected_config.json", best["config"])
    write_json(output_dir / "validation_selected_records.json", best["selected"])
    write_json(
        output_dir / "selection_summary.json",
        {
            "best_config": best["config"],
            "best_metrics": best["metrics"],
            "best_fixed_and_oracle": best["diagnostics"],
            "empirical_game": best["game"],
            "leaderboard": leaderboard,
            "n_configurations": len(leaderboard),
            "selection_design": {
                "stage_1": "all Judge/payoff mechanisms with relative TF-IDF plus structured features",
                "stage_2": "all Router/feature variants for the top eight mechanisms",
            },
            "test_has_not_been_used": True,
        },
    )
    print(f"Selected on validation only: {best['config']}")
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
