"""Fit separate COMPLETE/PRUNE gates on clean-train OOF outcomes."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v8_evidence_game.metrics import evaluate
from game_theory_experiments_v8_evidence_game.runtime import load_jsonl, write_json

from . import SCHEMA_VERSION
from .config import (
    A_ACTIONS, ARTIFACT_DIR, AUDIT_ACTIONS, RIDGE_ALPHAS, ROLLOUT_DIR, THRESHOLDS,
)
from .features import FEATURE_NAMES, gate_features


def _clean_split(records, excluded_keys=()):
    excluded = set(excluded_keys)
    first = {}
    for row in sorted(records, key=lambda value: int(value["index"])):
        if row["claim_key"] not in excluded:
            first.setdefault(row["claim_key"], int(row["index"]))
    return [row for row in records if first.get(row["claim_key"]) == int(row["index"])]


def _groups(records):
    grouped = defaultdict(dict)
    for row in records:
        grouped[int(row["index"])][row["a_action"]] = row
    for index, cells in grouped.items():
        missing = set(A_ACTIONS) - set(cells)
        if missing:
            raise RuntimeError(f"Claim {index} missing {sorted(missing)}")
    return dict(grouped)


def task_gain(row):
    delta = row["payoffs"]["a_actual_contribution"]
    return (
        1.00 * float(delta["evidence_f1"])
        + 0.50 * float(delta["fever"])
        + 0.15 * float(delta["evidence_precision"])
        + 0.15 * float(delta["evidence_recall"])
        - 0.01
    )


def _examples(groups):
    output = []
    for index, cells in groups.items():
        features = gate_features(cells["A-ACCEPT"])
        for action in AUDIT_ACTIONS:
            gain = task_gain(cells[action])
            output.append({
                "features": features, "action": action, "target": gain,
                "weight": 3.0 if gain > 1e-12 else 1.0, "group": index,
            })
    return output


def _oof(examples, alpha, folds=5):
    groups = sorted({int(row["group"]) for row in examples})
    folds = min(folds, len(groups))
    output = {}
    for fold in range(folds):
        model = ActionValueModel(AUDIT_ACTIONS, FEATURE_NAMES, alpha).fit([
            row for row in examples if int(row["group"]) % folds != fold
        ])
        held_groups = {int(row["group"]) for row in examples if int(row["group"]) % folds == fold}
        for group in held_groups:
            features = next(row["features"] for row in examples if int(row["group"]) == group)
            output[group] = model.predict(features)
    return output


def choose(values, complete_threshold, prune_threshold):
    margins = {
        "A-COMPLETE": float(values["A-COMPLETE"]) - complete_threshold,
        "A-PRUNE": float(values["A-PRUNE"]) - prune_threshold,
    }
    eligible = [action for action, margin in margins.items() if margin > 0.0]
    return max(sorted(eligible), key=lambda action: margins[action]) if eligible else "A-ACCEPT"


def _policy_metrics(groups, predictions, complete_threshold, prune_threshold):
    selected = []
    traces = []
    for index, cells in sorted(groups.items()):
        action = choose(predictions[index], complete_threshold, prune_threshold)
        selected.append(cells[action])
        traces.append({"index": index, "action": action, "predicted_values": predictions[index]})
    metrics = evaluate(selected)
    return metrics, selected, traces


def _select_train(groups, predictions):
    baseline = evaluate([cells["A-ACCEPT"] for cells in groups.values()])
    candidates = []
    for complete_threshold in THRESHOLDS:
        for prune_threshold in THRESHOLDS:
            metrics, selected, _ = _policy_metrics(groups, predictions, complete_threshold, prune_threshold)
            audits = [row for row in selected if row["a_action"] != "A-ACCEPT"]
            invalid = sum(not row["adversary"].get("protocol_valid", False) for row in audits) / len(audits) if audits else 0.0
            gains = [task_gain(row) for row in audits]
            safe = (
                bool(audits)
                and metrics["evidence_f1"] >= baseline["evidence_f1"] - 1e-12
                and metrics["fever_joint"] >= baseline["fever_joint"] - 1e-12
                and (sum(gains) / len(gains)) > 0.0
                and invalid <= 0.05
            )
            candidates.append({
                "complete_threshold": complete_threshold,
                "prune_threshold": prune_threshold, "safe": safe,
                "metrics": metrics, "audits": len(audits), "invalid_rate": invalid,
                "mean_gain_audited": sum(gains) / len(gains) if gains else 0.0,
            })
    safe = [row for row in candidates if row["safe"]]
    selected = max(
        safe or candidates,
        key=lambda row: (
            row["metrics"]["evidence_f1"], row["metrics"]["fever_joint"],
            row["metrics"]["evidence_precision"], row["mean_gain_audited"],
        ),
    )
    selected["selection_has_safe_candidate"] = bool(safe)
    return selected, candidates, baseline


def _fixed_and_oracle(train_groups, valid_groups):
    means = {"A-ACCEPT": 0.0, **{
        action: sum(task_gain(cells[action]) for cells in train_groups.values()) / len(train_groups)
        for action in AUDIT_ACTIONS
    }}
    fixed_action = max(sorted(A_ACTIONS), key=lambda action: means[action])
    fixed = evaluate([cells[fixed_action] for cells in valid_groups.values()])
    oracle_rows = [
        max(cells.values(), key=lambda row: 0.0 if row["a_action"] == "A-ACCEPT" else task_gain(row))
        for cells in valid_groups.values()
    ]
    return {"action": fixed_action, "train_mean_gain": means[fixed_action], "validation": fixed}, evaluate(oracle_rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    valid = _clean_split(raw_valid)
    valid_keys = {row["claim_key"] for row in valid}
    train = _clean_split(raw_train, valid_keys)
    train_groups, valid_groups = _groups(train), _groups(valid)
    examples = _examples(train_groups)
    model = fit_action_value_cv(examples, AUDIT_ACTIONS, FEATURE_NAMES, RIDGE_ALPHAS)
    oof = _oof(examples, model.alpha)
    threshold, candidates, train_p = _select_train(train_groups, oof)
    valid_predictions = {
        index: model.predict(gate_features(cells["A-ACCEPT"]))
        for index, cells in valid_groups.items()
    }
    dynamic, selected, traces = _policy_metrics(
        valid_groups, valid_predictions,
        threshold["complete_threshold"], threshold["prune_threshold"],
    )
    p_only = evaluate([cells["A-ACCEPT"] for cells in valid_groups.values()])
    fixed, oracle = _fixed_and_oracle(train_groups, valid_groups)
    audits = [row for row in selected if row["a_action"] != "A-ACCEPT"]
    invalid = sum(not row["adversary"].get("protocol_valid", False) for row in audits) / len(audits) if audits else 0.0
    ready = (
        threshold["selection_has_safe_candidate"]
        and len(dynamic["a_action_counts"]) >= 2
        and dynamic["evidence_f1"] > p_only["evidence_f1"]
        and dynamic["fever_joint"] >= p_only["fever_joint"]
        and invalid <= 0.05
    )
    keys = ("accuracy", "macro_f1", "evidence_precision", "evidence_recall", "evidence_f1", "fever_joint")
    artifact = Path(args.artifact_dir)
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "hierarchical_shortlist_A_router",
        "model": model.to_dict(), "complete_threshold": threshold["complete_threshold"],
        "prune_threshold": threshold["prune_threshold"],
        "selection_enabled": threshold["selection_has_safe_candidate"],
        "ready_for_test": ready,
    }
    summary = {
        "schema_version": SCHEMA_VERSION, "clean_train_claims": len(train_groups),
        "clean_valid_claims": len(valid_groups), "train_oof_selected": threshold,
        "train_oof_candidates": candidates, "train_p_only": train_p,
        "dynamic_validation": dynamic, "same_P_only_validation": p_only,
        "dynamic_minus_P_only": {key: dynamic[key] - p_only[key] for key in keys},
        "train_selected_fixed": fixed, "generated_candidate_oracle_validation": oracle,
        "validation_invalid_audit_rate": invalid,
        "validation_action_counts": dict(Counter(row["a_action"] for row in selected)),
        "ready_for_test": ready,
        "scope": "A-side evidence game only; P-side dynamic restoration is a later controlled step.",
    }
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_selected_records.json", selected)
    write_json(artifact / "validation_policy_traces.json", traces)
    write_json(artifact / "selection_summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"READY_FOR_TEST={ready}")


if __name__ == "__main__":
    main()
