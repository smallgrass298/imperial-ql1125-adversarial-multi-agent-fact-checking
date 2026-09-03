"""Fit V8.7 with train-grouped OOF selection and one clean validation check."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v6_1.learning import brier_score
from game_theory_experiments_v8_3_causal_audit.audit import (
    _delta, aggregate, proposer_result,
)
from game_theory_experiments_v8_4_candidate_ranker.fit_ranker import (
    _result_for_edit, _target,
)
from game_theory_experiments_v8_evidence_game.runtime import write_json
from game_theory_experiments_v8_6_semantic_edits.features import (
    FEATURE_NAMES, edit_features,
)
from game_theory_experiments_v8_6_semantic_edits.fit_policy import (
    atomic_oracle, clean_groups, enumerate_candidates, load_semantic_cache,
)

from . import SCHEMA_VERSION
from .config import (
    ACTIONS, ARTIFACT_DIR, BENEFIT_L2, BENEFIT_STEPS, BENEFIT_THRESHOLDS,
    EMBEDDING_CACHE, MIN_OOF_EDITS, PAIRWISE_ALPHA, TEST_TSV,
    TRAIN_ROLLOUT, VALID_ROLLOUT,
)
from .models import TwoStageActionModel


def candidate_examples(game_groups, cache):
    output = []
    for index, cells in game_groups.items():
        row = cells["A-ACCEPT"]
        base = proposer_result(row)
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                result = _result_for_edit(row, action, [candidate_index])
                output.append({
                    "features": edit_features(row, candidate_index, action, cache),
                    "action": action,
                    "target": _target(result, base),
                    "group": index,
                    "candidate_index": candidate_index,
                })
    return output


def fit_models(examples):
    return {
        action: TwoStageActionModel(FEATURE_NAMES, PAIRWISE_ALPHA).fit(
            [row for row in examples if row["action"] == action],
            benefit_steps=BENEFIT_STEPS, benefit_l2=BENEFIT_L2,
        )
        for action in ACTIONS
    }


def oof_candidate_predictions(examples, folds=5):
    output = {}
    group_ids = sorted({int(row["group"]) for row in examples})
    folds = min(folds, len(group_ids))
    for fold in range(folds):
        models = fit_models([
            row for row in examples if int(row["group"]) % folds != fold
        ])
        for row in examples:
            if int(row["group"]) % folds == fold:
                key = (int(row["group"]), row["action"], int(row["candidate_index"]))
                output[key] = models[row["action"]].predict(row["features"])
    return output


def predictions_for_groups(game_groups, cache, models=None, oof=None):
    output = {}
    for index, cells in game_groups.items():
        row = cells["A-ACCEPT"]
        action_values = {action: [] for action in ACTIONS}
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                features = edit_features(row, candidate_index, action, cache)
                prediction = (
                    oof[(index, action, candidate_index)] if oof is not None
                    else models[action].predict(features)
                )
                action_values[action].append({
                    "index": int(candidate_index),
                    "benefit_probability": float(prediction["benefit_probability"]),
                    "pairwise_rank_score": float(prediction["pairwise_rank_score"]),
                })
            action_values[action].sort(
                key=lambda value: value["pairwise_rank_score"], reverse=True,
            )
        output[index] = action_values
    return output


def choose(row, predictions, add_threshold, remove_threshold):
    options = [{
        "action": "ACCEPT", "index": None, "benefit_probability": 0.0,
        "pairwise_rank_score": 0.0, "margin": 0.0,
        "result": proposer_result(row),
    }]
    for action, threshold in (
        ("ADD", add_threshold), ("REMOVE", remove_threshold),
    ):
        eligible = [
            value for value in predictions[action]
            if value["benefit_probability"] >= threshold
        ]
        if eligible:
            candidate = max(
                eligible, key=lambda value: value["pairwise_rank_score"],
            )
            options.append({
                **candidate,
                "action": action,
                "margin": candidate["benefit_probability"] - threshold,
                "result": _result_for_edit(row, action, [candidate["index"]]),
            })
    return max(
        options,
        key=lambda value: (
            value["margin"], value["benefit_probability"],
            value["pairwise_rank_score"], value["action"],
        ),
    )


def evaluate_policy(game_groups, predictions, add_threshold, remove_threshold):
    results, traces = [], []
    for index, cells in sorted(game_groups.items()):
        selected = choose(
            cells["A-ACCEPT"], predictions[index],
            add_threshold, remove_threshold,
        )
        results.append(selected.pop("result"))
        traces.append({"claim_index": index, **selected})
    return aggregate(results), traces


def select_oof(game_groups, predictions):
    baseline = aggregate([
        proposer_result(cells["A-ACCEPT"]) for cells in game_groups.values()
    ])
    candidates = []
    for add_threshold in BENEFIT_THRESHOLDS:
        for remove_threshold in BENEFIT_THRESHOLDS:
            metrics, traces = evaluate_policy(
                game_groups, predictions, add_threshold, remove_threshold,
            )
            active = sum(row["action"] != "ACCEPT" for row in traces)
            safe = (
                active >= MIN_OOF_EDITS
                and metrics["evidence_f1"] >= baseline["evidence_f1"] - 1e-12
                and metrics["fever_joint"] >= baseline["fever_joint"] - 1e-12
            )
            candidates.append({
                "add_threshold": add_threshold,
                "remove_threshold": remove_threshold,
                "safe": safe,
                "metrics": metrics,
                "minus_p_only": _delta(metrics, baseline),
                "action_counts": dict(Counter(row["action"] for row in traces)),
            })
    safe = [row for row in candidates if row["safe"]]
    best = max(
        safe or candidates,
        key=lambda row: (
            row["metrics"]["evidence_f1"], row["metrics"]["fever_joint"],
            row["metrics"]["evidence_precision"],
        ),
    )
    return best, candidates, baseline, bool(safe)


def candidate_diagnostics(examples, predictions):
    output = {}
    for action in ACTIONS:
        rows = [row for row in examples if row["action"] == action]
        probs = []
        grouped = defaultdict(list)
        for row in rows:
            key = (int(row["group"]), action, int(row["candidate_index"]))
            prediction = predictions[key]
            probs.append(prediction["benefit_probability"])
            grouped[int(row["group"])].append((row, prediction))
        opportunities = 0
        selected_beneficial = 0
        exact_best = 0
        for candidates in grouped.values():
            if any(row["target"] > 1e-12 for row, _ in candidates):
                opportunities += 1
                selected = max(
                    candidates,
                    key=lambda value: value[1]["pairwise_rank_score"],
                )[0]
                best = max(candidates, key=lambda value: value[0]["target"])[0]
                selected_beneficial += int(selected["target"] > 1e-12)
                exact_best += int(selected["candidate_index"] == best["candidate_index"])
        output[action] = {
            "candidates": len(rows),
            "positive_prevalence": sum(row["target"] > 1e-12 for row in rows) / max(1, len(rows)),
            "benefit_brier": brier_score(probs, [row["target"] > 1e-12 for row in rows]),
            "opportunity_claims": opportunities,
            "top_rank_beneficial_recall": selected_beneficial / max(1, opportunities),
            "exact_best_candidate_recall": exact_best / max(1, opportunities),
        }
    return output


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(TRAIN_ROLLOUT))
    parser.add_argument("--valid", default=str(VALID_ROLLOUT))
    parser.add_argument("--test-tsv", default=str(TEST_TSV))
    parser.add_argument("--embeddings", default=str(EMBEDDING_CACHE))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    cache = load_semantic_cache(args.embeddings)
    train_groups, valid_groups, split_audit = clean_groups(
        args.train, args.valid, args.test_tsv,
    )
    train_examples = candidate_examples(train_groups, cache)
    train_oof = oof_candidate_predictions(train_examples)
    train_predictions = predictions_for_groups(train_groups, cache, oof=train_oof)
    selected_oof, candidates, train_p, enabled = select_oof(
        train_groups, train_predictions,
    )
    models = fit_models(train_examples)
    valid_examples = candidate_examples(valid_groups, cache)
    valid_candidate_predictions = {
        (int(row["group"]), row["action"], int(row["candidate_index"])):
        models[row["action"]].predict(row["features"])
        for row in valid_examples
    }
    valid_predictions = predictions_for_groups(valid_groups, cache, models=models)
    diagnostic, traces = evaluate_policy(
        valid_groups, valid_predictions,
        selected_oof["add_threshold"], selected_oof["remove_threshold"],
    )
    p_only = aggregate([
        proposer_result(cells["A-ACCEPT"]) for cells in valid_groups.values()
    ])
    oracle, oracle_traces = atomic_oracle(valid_groups)
    deployed = diagnostic if enabled else p_only
    ready = (
        enabled
        and diagnostic["evidence_f1"] > p_only["evidence_f1"]
        and diagnostic["fever_joint"] >= p_only["fever_joint"]
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "split_audit": split_audit,
        "gold_used_for_train_targets_only": True,
        "all_deployment_features_are_gold_free": True,
        "no_new_llm_calls": True,
        "design": {
            "stage_1": "action-specific probability that one atomic edit is beneficial",
            "stage_2": "within-claim pairwise candidate ranking",
            "separate_actions": list(ACTIONS),
            "pairwise_alpha_frozen_before_validation": PAIRWISE_ALPHA,
        },
        "train_oof_selected": selected_oof,
        "train_oof_safe_policy_exists": enabled,
        "train_oof_candidates": candidates,
        "train_p_only": train_p,
        "train_oof_candidate_diagnostics": candidate_diagnostics(train_examples, train_oof),
        "validation": {
            "p_only": p_only,
            "pairwise_diagnostic": diagnostic,
            "pairwise_deployed": deployed,
            "atomic_candidate_oracle": oracle,
            "diagnostic_minus_p_only": _delta(diagnostic, p_only),
            "oracle_minus_p_only": _delta(oracle, p_only),
            "diagnostic_action_counts": dict(Counter(row["action"] for row in traces)),
            "oracle_action_counts": dict(Counter(row["action"] for row in oracle_traces)),
            "candidate_diagnostics": candidate_diagnostics(
                valid_examples, valid_candidate_predictions,
            ),
        },
        "ready_for_test_candidate": ready,
        "test_has_not_been_run": True,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "two_stage_benefit_pairwise_dynamic_game",
        "models": {action: model.to_dict() for action, model in models.items()},
        "selection_enabled": enabled,
        "ready_for_test": ready,
        "add_threshold": selected_oof["add_threshold"],
        "remove_threshold": selected_oof["remove_threshold"],
        "train_claim_keys": sorted(cells["A-ACCEPT"]["claim_key"] for cells in train_groups.values()),
        "valid_claim_keys": sorted(cells["A-ACCEPT"]["claim_key"] for cells in valid_groups.values()),
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_traces.json", traces)
    print(json.dumps(summary["validation"], indent=2))
    print("\nTrain OOF candidate diagnostics:")
    print(json.dumps(summary["train_oof_candidate_diagnostics"], indent=2))
    print(f"TRAIN_OOF_SAFE_POLICY_EXISTS={enabled}")
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()
