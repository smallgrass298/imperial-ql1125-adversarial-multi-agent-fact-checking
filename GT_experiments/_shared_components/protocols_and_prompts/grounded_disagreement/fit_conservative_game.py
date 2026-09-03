"""Fit contextual QRE with a train-OOF-selected gain guard over Fixed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from game_theory_experiments_v4.runtime import load_jsonl, write_json
from game_theory_experiments_v11_independent_debate.fit_game import (
    TASK_KEYS,
    action_key,
    deltas,
    empirical_matrix,
    evaluate,
    fit_models,
    fixed_pair,
    groups,
    model_predictions,
    oof_predictions,
    qre,
    safety,
)

from . import SCHEMA_VERSION
from .config import ARTIFACT_DIR, QRE_GAIN_MARGINS, ROLLOUT_DIR
from .oracle_audit import oracle_summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_gated_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_gated_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def guarded_select(game, predictions, fixed_action, margin):
    rows, traces = [], []
    for index, cells in sorted(game.items()):
        trace = qre(predictions[index])
        candidate = action_key(trace["p_action"], trace["a_action"])
        predicted_gain = (
            predictions[index][candidate]["joint"]
            - predictions[index][fixed_action]["joint"]
        )
        selected = candidate if predicted_gain > margin else fixed_action
        p_action, a_action = selected.split("|", 1)
        rows.append(cells[selected])
        traces.append({
            "index": index,
            **trace,
            "qre_candidate_cell": candidate,
            "fixed_reference_cell": fixed_action,
            "predicted_candidate_gain_over_fixed": predicted_gain,
            "gain_margin": margin,
            "guard_switched_from_fixed": selected != fixed_action,
            "selected_cell": selected,
            "p_action": p_action,
            "a_action": a_action,
            "predicted_matrix": predictions[index],
        })
    return rows, traces


def task_safe(checks):
    return all(checks[key] for key in (
        "accuracy_safe", "macro_f1_safe", "evidence_f1_safe", "fever_safe",
        "mean_p_regret_bounded", "mean_a_regret_bounded",
    ))


def select_train_margin(game, predictions, fixed_action, fixed_metrics):
    candidates = []
    for margin in QRE_GAIN_MARGINS:
        rows, traces = guarded_select(game, predictions, fixed_action, margin)
        metrics = evaluate(rows)
        checks = safety(metrics, fixed_metrics, traces)
        candidates.append({
            "margin": margin,
            "metrics": metrics,
            "checks": checks,
            "rows": rows,
            "traces": traces,
            "switches": sum(value["guard_switched_from_fixed"] for value in traces),
        })
    safe = [value for value in candidates if task_safe(value["checks"])]
    pool = safe or candidates
    # The criterion is frozen before validation: maximise train-OOF joint
    # utility, then FEVER, then Evidence F1, then prefer the larger margin.
    selected = max(pool, key=lambda value: (
        value["metrics"]["mean_joint_utility"],
        value["metrics"]["fever_joint"],
        value["metrics"]["evidence_f1"],
        value["margin"],
    ))
    audit = [{
        "margin": value["margin"], "switches": value["switches"],
        "metrics": {key: value["metrics"][key] for key in TASK_KEYS},
        "checks": value["checks"], "task_safe": task_safe(value["checks"]),
    } for value in candidates]
    return selected, audit


def main():
    args = parse_args()
    train_rows = load_jsonl(args.train)
    valid_rows = load_jsonl(args.valid)
    train, valid = groups(train_rows), groups(valid_rows)
    if not train or not valid:
        raise RuntimeError("Complete V11.3 gated train and validation games are required")
    models = fit_models(train)
    train_predictions = oof_predictions(train, models)
    valid_predictions = model_predictions(valid, models)
    fixed_action, fixed_means, train_fixed_rows = fixed_pair(train, train)
    valid_fixed_rows = [cells[fixed_action] for cells in valid.values()]
    train_fixed = evaluate(train_fixed_rows)
    valid_fixed = evaluate(valid_fixed_rows)

    train_selected, margin_audit = select_train_margin(
        train, train_predictions, fixed_action, train_fixed,
    )
    selected_margin = train_selected["margin"]
    valid_dynamic_rows, valid_traces = guarded_select(
        valid, valid_predictions, fixed_action, selected_margin,
    )
    train_dynamic = train_selected["metrics"]
    train_traces = train_selected["traces"]
    valid_dynamic = evaluate(valid_dynamic_rows)
    train_checks = safety(train_dynamic, train_fixed, train_traces)
    valid_checks = safety(valid_dynamic, valid_fixed, valid_traces)

    correction_path = Path(args.artifact_dir) / "correction_gate_summary.json"
    correction = json.loads(correction_path.read_text())
    correction_safe = bool(
        correction["train_oof"]["correction_gate_safe"]
        and correction["validation"]["correction_gate_safe"]
    )
    ready = all(train_checks.values()) and all(valid_checks.values()) and correction_safe
    summary = {
        "schema_version": SCHEMA_VERSION,
        "game_definition": (
            "independent 2x2 P/A -> symmetric disagreement certificates -> "
            "two-order blind arbitration -> train-value correction gate -> "
            "contextual QRE with fixed-reference gain guard"
        ),
        "test_not_run": True,
        "gold_hidden_at_inference": True,
        "gold_used_for_train_payoff_targets_and_offline_metrics_only": True,
        "complete_payoff_matrix": True,
        "clean_train_claims": len(train),
        "clean_validation_claims": len(valid),
        "empirical_train_payoff_matrix": empirical_matrix(train),
        "average_empirical_qre": qre(empirical_matrix(train)),
        "models": {key: model.to_dict() for key, model in models.items()},
        "router_cv": {key: model.cv_diagnostics for key, model in models.items()},
        "train_selected_fixed_pair": {
            "cell": fixed_action,
            "train_mean_joint_utility_by_cell": fixed_means,
            "train_oof_metrics": train_fixed,
        },
        "qre_gain_guard": {
            "selected_on": "grouped_train_oof_only",
            "selected_margin": selected_margin,
            "margin_candidates": margin_audit,
        },
        "train_oof_dynamic": train_dynamic,
        "train_oof_dynamic_minus_fixed": deltas(train_dynamic, train_fixed),
        "train_oof_checks": train_checks,
        "validation_fixed": valid_fixed,
        "validation_dynamic": valid_dynamic,
        "validation_dynamic_minus_fixed": deltas(valid_dynamic, valid_fixed),
        "validation_checks": valid_checks,
        "correction_gate_checks": {
            "train_oof": correction["train_oof"],
            "validation": correction["validation"],
            "both_splits_safe": correction_safe,
        },
        "post_repair_action_space_oracle": {
            "train": {
                mode: oracle_summary(train_rows, mode)
                for mode in ("role_local", "full_joint")
            },
            "valid": {
                mode: oracle_summary(valid_rows, mode)
                for mode in ("role_local", "full_joint")
            },
        },
        "ready_for_test_candidate": ready,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "conservative_contextual_qre_with_grounded_disagreement_gate",
        "fixed_reference_cell": fixed_action,
        "qre_gain_margin": selected_margin,
        "models": {key: model.to_dict() for key, model in models.items()},
        "correction_gate_policy": json.loads(
            (Path(args.artifact_dir) / "correction_gate_policy.json").read_text()
        ),
        "validation_checks": valid_checks,
        "ready_for_test": ready,
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_selected_records.json", valid_dynamic_rows)
    write_json(artifact / "validation_traces.json", valid_traces)
    print(json.dumps(summary, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()

