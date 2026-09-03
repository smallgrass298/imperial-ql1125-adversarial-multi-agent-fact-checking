"""Fit action-specific semantic marginal-contribution models on clean train."""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v8_evidence_game.runtime import load_jsonl, write_json
from game_theory_experiments_v8_3_causal_audit.audit import (
    _delta, aggregate, proposer_result,
)
from game_theory_experiments_v8_4_candidate_ranker.fit_ranker import (
    _result_for_edit, _target,
)
from game_theory_experiments_v8_5_1_post_selector.fit_selector import (
    clean_split, groups, test_claim_keys,
)

from . import SCHEMA_VERSION
from .config import (
    ACTIONS, ALPHAS, ARTIFACT_DIR, EMBEDDING_CACHE, MIN_OOF_EDITS,
    TEST_TSV, THRESHOLDS, TRAIN_ROLLOUT, VALID_ROLLOUT,
)
from .features import FEATURE_NAMES, SemanticCache, edit_features


def load_semantic_cache(path):
    with Path(path).open("rb") as handle:
        return SemanticCache(pickle.load(handle))


def clean_groups(train_path, valid_path, test_path):
    test_keys = test_claim_keys(test_path)
    raw_train, raw_valid = load_jsonl(train_path), load_jsonl(valid_path)
    valid = clean_split(raw_valid, test_keys)
    valid_keys = {row["claim_key"] for row in valid}
    train = clean_split(raw_train, test_keys | valid_keys)
    return groups(train), groups(valid), {
        "test_claim_keys_read_without_labels": len(test_keys),
        "clean_train_claims": len({row["claim_key"] for row in train}),
        "clean_valid_claims": len(valid_keys),
        "excluded_train_test_overlap_claims": len({row["claim_key"] for row in raw_train} & test_keys),
        "excluded_valid_test_overlap_claims": len({row["claim_key"] for row in raw_valid} & test_keys),
    }


def enumerate_candidates(row):
    base = proposer_result(row)
    visible = set(row["visible_evidence_indices"])
    selected = set(base["evidence"])
    return {
        "ADD": sorted(visible - selected),
        "REMOVE": sorted(selected) if len(selected) > 1 else [],
    }


def examples(game_groups, cache):
    output = []
    for index, cells in game_groups.items():
        row = cells["A-ACCEPT"]
        base = proposer_result(row)
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                result = _result_for_edit(row, action, [candidate_index])
                target = _target(result, base)
                output.append({
                    "features": edit_features(row, candidate_index, action, cache),
                    "action": action,
                    "target": target,
                    "weight": 5.0 if target > 1e-12 else (2.0 if target < -1e-12 else 0.5),
                    "group": index,
                    "candidate_index": candidate_index,
                })
    if not output:
        raise RuntimeError("No semantic edit candidates")
    return output


def oof_predictions(train_examples, alpha, folds=5):
    output = {}
    group_ids = sorted({int(row["group"]) for row in train_examples})
    folds = min(folds, len(group_ids))
    for fold in range(folds):
        model = ActionValueModel(ACTIONS, FEATURE_NAMES, alpha).fit([
            row for row in train_examples if int(row["group"]) % folds != fold
        ])
        for row in train_examples:
            if int(row["group"]) % folds == fold:
                key = (int(row["group"]), row["action"], int(row["candidate_index"]))
                output[key] = model.predict(row["features"])[row["action"]]
    return output


def predictions_for_groups(game_groups, cache, model=None, oof=None):
    output = {}
    for index, cells in game_groups.items():
        row = cells["A-ACCEPT"]
        values = {action: [] for action in ACTIONS}
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                features = edit_features(row, candidate_index, action, cache)
                score = (
                    oof[(index, action, candidate_index)] if oof is not None
                    else model.predict(features)[action]
                )
                values[action].append((float(score), int(candidate_index)))
            values[action].sort(reverse=True)
        output[index] = values
    return output


def choose(row, predictions, add_threshold, remove_threshold):
    options = [(0.0, "ACCEPT", None, proposer_result(row), 0.0)]
    for action, threshold in (
        ("ADD", add_threshold), ("REMOVE", remove_threshold),
    ):
        if predictions[action]:
            score, index = predictions[action][0]
            margin = score - threshold
            if margin > 0.0:
                options.append((margin, action, index, _result_for_edit(row, action, [index]), score))
    return max(options, key=lambda value: (value[0], value[1]))


def evaluate_policy(game_groups, predictions, add_threshold, remove_threshold):
    results, traces = [], []
    for index, cells in sorted(game_groups.items()):
        row = cells["A-ACCEPT"]
        margin, action, candidate_index, result, score = choose(
            row, predictions[index], add_threshold, remove_threshold,
        )
        results.append(result)
        traces.append({
            "index": index, "action": action, "candidate_index": candidate_index,
            "predicted_gain": score, "threshold_margin": margin,
        })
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
    best = max(
        safe or candidates,
        key=lambda row: (
            row["metrics"]["evidence_f1"], row["metrics"]["fever_joint"],
            row["metrics"]["evidence_precision"],
        ),
    )
    return best, candidates, baseline, bool(safe)


def atomic_oracle(game_groups):
    results, traces = [], []
    for index, cells in sorted(game_groups.items()):
        row = cells["A-ACCEPT"]
        base = proposer_result(row)
        options = [(0.0, "ACCEPT", None, base)]
        for action, indices in enumerate_candidates(row).items():
            for candidate_index in indices:
                result = _result_for_edit(row, action, [candidate_index])
                options.append((_target(result, base), action, candidate_index, result))
        gain, action, candidate_index, result = max(
            options, key=lambda value: (value[0], value[1]),
        )
        results.append(result)
        traces.append({
            "index": index, "action": action,
            "candidate_index": candidate_index, "actual_gain": gain,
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
    train_examples = examples(train_groups, cache)
    model = fit_action_value_cv(
        train_examples, ACTIONS, FEATURE_NAMES, ALPHAS,
    )
    oof = oof_predictions(train_examples, model.alpha)
    train_predictions = predictions_for_groups(train_groups, cache, oof=oof)
    selected_oof, candidates, train_p, enabled = select_oof(
        train_groups, train_predictions,
    )
    valid_predictions = predictions_for_groups(valid_groups, cache, model=model)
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
        "gold_used_for_train_marginal_contribution_targets_only": True,
        "validation_and_test_features_are_gold_free": True,
        "no_new_llm_collection": True,
        "semantic_backbone_is_frozen": True,
        "atomic_train_candidates": len(train_examples),
        "model": model.to_dict(),
        "train_oof_selected": selected_oof,
        "train_oof_safe_policy_exists": enabled,
        "train_oof_candidates": candidates,
        "train_p_only": train_p,
        "validation": {
            "p_only": p_only,
            "semantic_edit_diagnostic": diagnostic,
            "semantic_edit_deployed": deployed,
            "atomic_candidate_oracle": oracle,
            "diagnostic_minus_p_only": _delta(diagnostic, p_only),
            "oracle_minus_p_only": _delta(oracle, p_only),
            "diagnostic_action_counts": dict(Counter(row["action"] for row in traces)),
            "oracle_action_counts": dict(Counter(row["action"] for row in oracle_traces)),
        },
        "ready_for_test_candidate": ready,
        "test_has_not_been_run": True,
        "stopping_rule": (
            "Run test only if grouped train OOF is safe and clean validation "
            "improves Evidence F1 without lowering FEVER joint."
        ),
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "semantic_atomic_marginal_contribution_game",
        "model": model.to_dict(),
        "selection_enabled": enabled,
        "ready_for_test": ready,
        "add_threshold": selected_oof["add_threshold"],
        "remove_threshold": selected_oof["remove_threshold"],
        "train_claim_keys": sorted(row["claim_key"] for row in [
            cells["A-ACCEPT"] for cells in train_groups.values()
        ]),
        "valid_claim_keys": sorted(row["claim_key"] for row in [
            cells["A-ACCEPT"] for cells in valid_groups.values()
        ]),
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_traces.json", traces)
    write_json(artifact / "validation_oracle_traces.json", oracle_traces)
    print(json.dumps(summary["validation"], indent=2))
    print(f"TRAIN_OOF_SAFE_POLICY_EXISTS={enabled}")
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()
