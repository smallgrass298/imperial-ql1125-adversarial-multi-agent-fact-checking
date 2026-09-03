"""Fit a train-OOF post-audit selector on frozen V8.5 reports."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v7.collect_game import claim_key
from game_theory_experiments_v8_evidence_game.metrics import evaluate
from game_theory_experiments_v8_evidence_game.runtime import load_jsonl, write_json
from game_theory_experiments_v8_5_shortlist_game.fit_policy import task_gain

from . import SCHEMA_VERSION
from .config import (
    ACTIONS, ALPHAS, ARTIFACT_DIR, ROLLOUT_DIR, SOURCE_ARTIFACT_DIR,
    TEST_TSV, THRESHOLDS,
)
from .features import FEATURE_NAMES, post_features


ALL_ACTIONS = ("A-ACCEPT", *ACTIONS)
METRIC_KEYS = (
    "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
    "evidence_f1", "fever_joint",
)


def test_claim_keys(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return {
            claim_key(str(row.get("statement", "")))
            for row in csv.DictReader(handle, delimiter="\t")
            if str(row.get("statement", "")).strip()
        }


def clean_split(records, excluded_keys=()):
    excluded = set(excluded_keys)
    first = {}
    for row in sorted(records, key=lambda value: int(value["index"])):
        if row["claim_key"] not in excluded:
            first.setdefault(row["claim_key"], int(row["index"]))
    return [row for row in records if first.get(row["claim_key"]) == int(row["index"])]


def groups(records):
    output = defaultdict(dict)
    for row in records:
        output[int(row["index"])][row["a_action"]] = row
    for index, cells in output.items():
        missing = set(ALL_ACTIONS) - set(cells)
        if missing:
            raise RuntimeError(f"Claim {index} missing {sorted(missing)}")
    return dict(output)


def examples(train_groups):
    output = []
    for index, cells in train_groups.items():
        for action in ACTIONS:
            row = cells[action]
            gain = task_gain(row)
            output.append({
                "features": post_features(row), "action": action,
                "target": gain, "weight": 4.0 if gain > 1e-12 else 1.0,
                "group": index,
            })
    return output


def oof_predictions(train_examples, alpha, folds=5):
    group_ids = sorted({int(row["group"]) for row in train_examples})
    folds = min(folds, len(group_ids))
    output = {}
    for fold in range(folds):
        model = ActionValueModel(ACTIONS, FEATURE_NAMES, alpha).fit([
            row for row in train_examples if int(row["group"]) % folds != fold
        ])
        for group in [value for value in group_ids if value % folds == fold]:
            output[group] = {
                action: model.predict(next(
                    row["features"] for row in train_examples
                    if int(row["group"]) == group and row["action"] == action
                ))[action]
                for action in ACTIONS
            }
    return output


def choose(values, complete_threshold, prune_threshold):
    margins = {
        "A-COMPLETE": float(values["A-COMPLETE"]) - complete_threshold,
        "A-PRUNE": float(values["A-PRUNE"]) - prune_threshold,
    }
    eligible = [action for action, margin in margins.items() if margin > 0.0]
    return max(sorted(eligible), key=lambda action: margins[action]) if eligible else "A-ACCEPT"


def evaluate_selector(game_groups, predictions, complete_threshold, prune_threshold):
    selected, traces = [], []
    for index, cells in sorted(game_groups.items()):
        action = choose(predictions[index], complete_threshold, prune_threshold)
        selected.append(cells[action])
        traces.append({"index": index, "action": action, "predicted_values": predictions[index]})
    return evaluate(selected), selected, traces


def select_oof(train_groups, predictions):
    baseline = evaluate([cells["A-ACCEPT"] for cells in train_groups.values()])
    candidates = []
    for complete_threshold in THRESHOLDS:
        for prune_threshold in THRESHOLDS:
            metrics, selected, _ = evaluate_selector(
                train_groups, predictions, complete_threshold, prune_threshold,
            )
            audits = [row for row in selected if row["a_action"] != "A-ACCEPT"]
            gains = [task_gain(row) for row in audits]
            invalid = sum(not row["adversary"].get("protocol_valid", False) for row in audits) / len(audits) if audits else 0.0
            safe = (
                bool(audits)
                and metrics["evidence_f1"] >= baseline["evidence_f1"] - 1e-12
                and metrics["fever_joint"] >= baseline["fever_joint"] - 1e-12
                and sum(gains) / len(gains) > 0.0
                and invalid <= 0.05
            )
            candidates.append({
                "complete_threshold": complete_threshold,
                "prune_threshold": prune_threshold, "safe": safe,
                "metrics": metrics, "audits": len(audits),
                "mean_gain_audited": sum(gains) / len(gains) if gains else 0.0,
                "invalid_rate": invalid,
            })
    safe = [row for row in candidates if row["safe"]]
    best = max(
        safe or candidates,
        key=lambda row: (
            row["metrics"]["evidence_f1"], row["metrics"]["fever_joint"],
            row["metrics"]["evidence_precision"], row["mean_gain_audited"],
        ),
    )
    return best, candidates, baseline, bool(safe)


def fixed_and_oracle(train_groups, valid_groups):
    means = {"A-ACCEPT": 0.0, **{
        action: sum(task_gain(cells[action]) for cells in train_groups.values()) / len(train_groups)
        for action in ACTIONS
    }}
    fixed_action = max(sorted(ALL_ACTIONS), key=lambda action: means[action])
    fixed = evaluate([cells[fixed_action] for cells in valid_groups.values()])
    oracle = evaluate([
        max(cells.values(), key=lambda row: 0.0 if row["a_action"] == "A-ACCEPT" else task_gain(row))
        for cells in valid_groups.values()
    ])
    return {"action": fixed_action, "train_mean_gain": means[fixed_action], "validation": fixed}, oracle


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--test-tsv", default=str(TEST_TSV))
    parser.add_argument("--pre-router-records", default=str(SOURCE_ARTIFACT_DIR / "validation_selected_records.json"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    test_keys = test_claim_keys(args.test_tsv)
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    valid = clean_split(raw_valid, test_keys)
    valid_keys = {row["claim_key"] for row in valid}
    train = clean_split(raw_train, test_keys | valid_keys)
    train_groups, valid_groups = groups(train), groups(valid)
    train_examples = examples(train_groups)
    model = fit_action_value_cv(train_examples, ACTIONS, FEATURE_NAMES, ALPHAS)
    oof = oof_predictions(train_examples, model.alpha)
    selected_oof, candidates, train_p, enabled = select_oof(train_groups, oof)
    valid_predictions = {
        index: {
            action: model.predict(post_features(cells[action]))[action]
            for action in ACTIONS
        }
        for index, cells in valid_groups.items()
    }
    diagnostic, diagnostic_rows, traces = evaluate_selector(
        valid_groups, valid_predictions,
        selected_oof["complete_threshold"], selected_oof["prune_threshold"],
    )
    p_rows = [cells["A-ACCEPT"] for cells in valid_groups.values()]
    p_only = evaluate(p_rows)
    deployed_rows = diagnostic_rows if enabled else p_rows
    deployed = evaluate(deployed_rows)
    fixed, oracle = fixed_and_oracle(train_groups, valid_groups)
    ready = (
        enabled and len(diagnostic["a_action_counts"]) >= 2
        and diagnostic["evidence_f1"] > p_only["evidence_f1"]
        and diagnostic["fever_joint"] >= p_only["fever_joint"]
    )
    pre_router = None
    pre_path = Path(args.pre_router_records)
    if pre_path.exists():
        raw = json.loads(pre_path.read_text(encoding="utf-8"))
        clean = clean_split([row for row in raw if row["claim_key"] in valid_keys], test_keys)
        pre_router = evaluate(clean)
    artifact = Path(args.artifact_dir)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "split_audit": {
            "test_claim_keys_read_without_labels": len(test_keys),
            "clean_train_claims": len(train_groups), "clean_valid_claims": len(valid_groups),
            "excluded_train_test_overlap_claims": len({row["claim_key"] for row in raw_train} & test_keys),
            "excluded_valid_test_overlap_claims": len({row["claim_key"] for row in raw_valid} & test_keys),
        },
        "train_oof_selected": selected_oof,
        "train_oof_safe_policy_exists": enabled,
        "train_oof_candidates": candidates, "train_p_only": train_p,
        "post_selector_diagnostic_validation": diagnostic,
        "deployed_validation": deployed,
        "same_P_only_validation": p_only,
        "pre_output_router_validation": pre_router,
        "train_selected_fixed": fixed,
        "generated_candidate_oracle_validation": oracle,
        "post_selector_minus_P_only": {
            key: diagnostic[key] - p_only[key] for key in METRIC_KEYS
        },
        "validation_action_counts": dict(Counter(row["a_action"] for row in diagnostic_rows)),
        "ready_for_test_candidate": ready,
        "test_implementation_ready": False,
        "test_has_not_been_run": True,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "post_audit_actual_contribution_selector",
        "model": model.to_dict(), "selection_enabled": enabled,
        "complete_threshold": selected_oof["complete_threshold"],
        "prune_threshold": selected_oof["prune_threshold"],
        "train_claim_keys": sorted({row["claim_key"] for row in train}),
        "valid_claim_keys": sorted(valid_keys), "test_claim_keys_excluded": sorted(test_keys),
    }
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "validation_diagnostic_records.json", diagnostic_rows)
    write_json(artifact / "validation_traces.json", traces)
    print(json.dumps(summary, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={ready}")
    print("No test implementation or test job is included.")


if __name__ == "__main__":
    main()

