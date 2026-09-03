"""Fit a FEVER/recall-constrained utility gate plus pairwise candidate ranker."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel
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
from game_theory_experiments_v8_7_pairwise_game.models import PairwiseRanker

from . import SCHEMA_VERSION
from .config import (
    ACTIONS, ARTIFACT_DIR, EMBEDDING_CACHE, MIN_OOF_EDITS, PAIRWISE_ALPHA,
    TEST_TSV, THRESHOLDS, TRAIN_ROLLOUT, UNSAFE_TARGET, VALID_ROLLOUT,
    VALUE_ALPHA,
)


def constrained_examples(game_groups, cache):
    output = []
    for index, cells in game_groups.items():
        row = cells["A-ACCEPT"]
        base = proposer_result(row)
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                result = _result_for_edit(row, action, [candidate_index])
                raw_target = _target(result, base)
                fever_delta = int(result["fever_ok"]) - int(base["fever_ok"])
                recall_delta = result["evidence_recall"] - base["evidence_recall"]
                safe = fever_delta >= 0 and recall_delta >= -1e-12
                constrained = raw_target if safe else UNSAFE_TARGET
                output.append({
                    "features": edit_features(row, candidate_index, action, cache),
                    "action": action,
                    "target": constrained,
                    "raw_target": raw_target,
                    "safe": safe,
                    "fever_delta": fever_delta,
                    "recall_delta": recall_delta,
                    "weight": 5.0 if constrained > 1e-12 else (4.0 if not safe else 1.0),
                    "group": index,
                    "candidate_index": candidate_index,
                })
    return output


def fit_models(examples):
    value = ActionValueModel(ACTIONS, FEATURE_NAMES, VALUE_ALPHA).fit(examples)
    rankers = {
        action: PairwiseRanker(FEATURE_NAMES, PAIRWISE_ALPHA).fit([
            row for row in examples if row["action"] == action
        ])
        for action in ACTIONS
    }
    return value, rankers


def oof_candidate_predictions(examples, folds=5):
    output = {}
    groups = sorted({int(row["group"]) for row in examples})
    folds = min(folds, len(groups))
    for fold in range(folds):
        value, rankers = fit_models([
            row for row in examples if int(row["group"]) % folds != fold
        ])
        for row in examples:
            if int(row["group"]) % folds == fold:
                action = row["action"]
                key = (int(row["group"]), action, int(row["candidate_index"]))
                output[key] = {
                    "expected_constrained_utility": value.predict(row["features"])[action],
                    "pairwise_rank_score": rankers[action].predict(row["features"]),
                }
    return output


def predictions_for_groups(game_groups, cache, value=None, rankers=None, oof=None):
    output = {}
    for index, cells in game_groups.items():
        row = cells["A-ACCEPT"]
        action_values = {action: [] for action in ACTIONS}
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                features = edit_features(row, candidate_index, action, cache)
                prediction = (
                    oof[(index, action, candidate_index)] if oof is not None
                    else {
                        "expected_constrained_utility": value.predict(features)[action],
                        "pairwise_rank_score": rankers[action].predict(features),
                    }
                )
                action_values[action].append({
                    "index": int(candidate_index),
                    "expected_constrained_utility": float(prediction["expected_constrained_utility"]),
                    "pairwise_rank_score": float(prediction["pairwise_rank_score"]),
                })
            action_values[action].sort(
                key=lambda item: item["pairwise_rank_score"], reverse=True,
            )
        output[index] = action_values
    return output


def choose(row, predictions, add_threshold, remove_threshold):
    options = [{
        "action": "ACCEPT", "candidate_index": None,
        "expected_constrained_utility": 0.0, "pairwise_rank_score": 0.0,
        "margin": 0.0, "result": proposer_result(row),
    }]
    for action, threshold in (
        ("ADD", add_threshold), ("REMOVE", remove_threshold),
    ):
        if not predictions[action]:
            continue
        candidate = predictions[action][0]
        margin = candidate["expected_constrained_utility"] - threshold
        if margin > 0.0:
            options.append({
                "action": action,
                "candidate_index": candidate["index"],
                "expected_constrained_utility": candidate["expected_constrained_utility"],
                "pairwise_rank_score": candidate["pairwise_rank_score"],
                "margin": margin,
                "result": _result_for_edit(row, action, [candidate["index"]]),
            })
    return max(
        options,
        key=lambda item: (
            item["margin"], item["expected_constrained_utility"], item["action"],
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
    for add_threshold in THRESHOLDS:
        for remove_threshold in THRESHOLDS:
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
    selected = max(
        safe or candidates,
        key=lambda row: (
            row["metrics"]["evidence_f1"], row["metrics"]["fever_joint"],
            row["metrics"]["evidence_precision"],
        ),
    )
    return selected, candidates, baseline, bool(safe)


def candidate_diagnostics(examples, predictions):
    output = {}
    for action in ACTIONS:
        rows = [row for row in examples if row["action"] == action]
        grouped = defaultdict(list)
        for row in rows:
            key = (int(row["group"]), action, int(row["candidate_index"]))
            grouped[int(row["group"])].append((row, predictions[key]))
        opportunity = 0
        top_safe_beneficial = 0
        exact_best = 0
        for candidates in grouped.values():
            beneficial = [row for row, _ in candidates if row["target"] > 1e-12]
            if not beneficial:
                continue
            opportunity += 1
            selected = max(
                candidates, key=lambda item: item[1]["pairwise_rank_score"],
            )[0]
            best = max(candidates, key=lambda item: item[0]["target"])[0]
            top_safe_beneficial += int(selected["target"] > 1e-12)
            exact_best += int(selected["candidate_index"] == best["candidate_index"])
        output[action] = {
            "candidates": len(rows),
            "unsafe_candidate_rate": sum(not row["safe"] for row in rows) / max(1, len(rows)),
            "safe_beneficial_candidate_rate": sum(row["target"] > 1e-12 for row in rows) / max(1, len(rows)),
            "opportunity_claims": opportunity,
            "top_rank_safe_beneficial_recall": top_safe_beneficial / max(1, opportunity),
            "exact_best_candidate_recall": exact_best / max(1, opportunity),
        }
    return output


def constrained_oracle(game_groups):
    results, traces = [], []
    for index, cells in sorted(game_groups.items()):
        row = cells["A-ACCEPT"]
        base = proposer_result(row)
        options = [(0.0, "ACCEPT", None, base)]
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                result = _result_for_edit(row, action, [candidate_index])
                fever_delta = int(result["fever_ok"]) - int(base["fever_ok"])
                recall_delta = result["evidence_recall"] - base["evidence_recall"]
                if fever_delta >= 0 and recall_delta >= -1e-12:
                    options.append((_target(result, base), action, candidate_index, result))
        gain, action, candidate_index, result = max(
            options, key=lambda item: (item[0], item[1]),
        )
        results.append(result)
        traces.append({
            "claim_index": index, "action": action,
            "candidate_index": candidate_index, "constrained_actual_gain": gain,
        })
    return aggregate(results), traces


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
    train_examples = constrained_examples(train_groups, cache)
    train_oof = oof_candidate_predictions(train_examples)
    train_predictions = predictions_for_groups(train_groups, cache, oof=train_oof)
    selected_oof, candidates, train_p, enabled = select_oof(
        train_groups, train_predictions,
    )
    value, rankers = fit_models(train_examples)
    valid_examples = constrained_examples(valid_groups, cache)
    valid_candidate_predictions = {
        (int(row["group"]), row["action"], int(row["candidate_index"])): {
            "expected_constrained_utility": value.predict(row["features"])[row["action"]],
            "pairwise_rank_score": rankers[row["action"]].predict(row["features"]),
        }
        for row in valid_examples
    }
    valid_predictions = predictions_for_groups(
        valid_groups, cache, value=value, rankers=rankers,
    )
    diagnostic, traces = evaluate_policy(
        valid_groups, valid_predictions,
        selected_oof["add_threshold"], selected_oof["remove_threshold"],
    )
    p_only = aggregate([
        proposer_result(cells["A-ACCEPT"]) for cells in valid_groups.values()
    ])
    oracle, oracle_traces = atomic_oracle(valid_groups)
    safe_oracle, safe_oracle_traces = constrained_oracle(valid_groups)
    deployed = diagnostic if enabled else p_only
    ready = (
        enabled
        and diagnostic["evidence_f1"] > p_only["evidence_f1"]
        and diagnostic["fever_joint"] >= p_only["fever_joint"]
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "split_audit": split_audit,
        "gold_used_for_train_constraint_targets_only": True,
        "deployment_features_are_gold_free": True,
        "no_new_llm_calls": True,
        "design": {
            "candidate_rank": "within-claim pairwise constrained utility",
            "action_choice": "comparable predicted constrained utility",
            "remove_safety_constraint": "no FEVER loss and no evidence-recall loss on train target",
            "separate_action_thresholds": True,
        },
        "train_oof_selected": selected_oof,
        "train_oof_safe_policy_exists": enabled,
        "train_oof_candidates": candidates,
        "train_p_only": train_p,
        "train_oof_candidate_diagnostics": candidate_diagnostics(train_examples, train_oof),
        "validation": {
            "p_only": p_only,
            "constrained_diagnostic": diagnostic,
            "constrained_deployed": deployed,
            "atomic_candidate_oracle": oracle,
            "constrained_atomic_oracle": safe_oracle,
            "diagnostic_minus_p_only": _delta(diagnostic, p_only),
            "oracle_minus_p_only": _delta(oracle, p_only),
            "diagnostic_action_counts": dict(Counter(row["action"] for row in traces)),
            "oracle_action_counts": dict(Counter(row["action"] for row in oracle_traces)),
            "constrained_oracle_action_counts": dict(Counter(
                row["action"] for row in safe_oracle_traces
            )),
            "candidate_diagnostics": candidate_diagnostics(
                valid_examples, valid_candidate_predictions,
            ),
        },
        "ready_for_test_candidate": ready,
        "test_has_not_been_run": True,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "fever_recall_constrained_pairwise_best_response",
        "value_model": value.to_dict(),
        "rankers": {action: model.to_dict() for action, model in rankers.items()},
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
