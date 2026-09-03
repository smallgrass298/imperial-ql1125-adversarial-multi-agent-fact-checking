"""Fit stage-correct P-then-A Routers and a sequential logit equilibrium."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from game_theory_experiments_v4.runtime import load_jsonl, write_json
from game_theory_experiments_v6_1.learning import (
    ActionValueModel,
    fit_action_value_cv,
    softmax,
)
from game_theory_experiments_v11_independent_debate.fit_game import (
    TASK_KEYS,
    action_key,
    deltas,
    empirical_matrix,
    evaluate,
    groups,
    safety,
)

from . import SCHEMA_VERSION
from .config import (
    A_ACTIONS,
    ALPHAS,
    ARTIFACT_DIR,
    A_TEMPERATURE,
    CELL_ACTIONS,
    EMBEDDING_CACHE,
    FOLDS,
    GAIN_MARGINS,
    P_ACTIONS,
    PROJECTOR_PATH,
    P_TEMPERATURE,
    SOURCE_CORRECTION_SUMMARY,
    TRAIN_GAME,
    VALID_GAME,
)
from .semantic_features import (
    A_FEATURE_NAMES,
    P_ANTICIPATION_FEATURE_NAMES,
    P_FEATURE_NAMES,
    SemanticCache,
    a_features,
    anticipation_features,
    fit_projectors,
    pre_features,
    save_projectors,
)


MODEL_SPECS = {
    "p_cell": (CELL_ACTIONS, P_FEATURE_NAMES),
    "pre_joint_cell": (CELL_ACTIONS, P_FEATURE_NAMES),
    "a_anticipation": (A_ACTIONS, P_ANTICIPATION_FEATURE_NAMES),
    "a_response": (A_ACTIONS, A_FEATURE_NAMES),
    "joint_guard": (A_ACTIONS, A_FEATURE_NAMES),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(TRAIN_GAME))
    parser.add_argument("--valid", default=str(VALID_GAME))
    parser.add_argument("--embeddings", default=str(EMBEDDING_CACHE))
    parser.add_argument("--projector", default=str(PROJECTOR_PATH))
    parser.add_argument("--correction-summary", default=str(SOURCE_CORRECTION_SUMMARY))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def representative_rows(game):
    return [next(iter(cells.values())) for _, cells in sorted(game.items())]


def all_rows(game):
    return [row for cells in game.values() for row in cells.values()]


def row_for_p(cells, p_action):
    return next(row for row in cells.values() if row["p_action"] == p_action)


def best_fixed_action(train):
    means = {
        action: sum(cells[action]["payoffs"]["joint_utility"] for cells in train.values()) / len(train)
        for action in CELL_ACTIONS
    }
    return max(sorted(CELL_ACTIONS), key=lambda action: means[action]), means


def p_cell_examples(game, fixed_action, cache, projectors):
    output = []
    for index, cells in game.items():
        values = pre_features(next(iter(cells.values())), cache, projectors)
        baseline = float(cells[fixed_action]["payoffs"]["proposer_utility"])
        for action, row in cells.items():
            output.append({
                "features": values,
                "action": action,
                "target": float(row["payoffs"]["proposer_utility"]) - baseline,
                "weight": 1.0,
                "group": int(index),
            })
    return output


def pre_joint_cell_examples(game, fixed_action, cache, projectors):
    output = []
    for index, cells in game.items():
        values = pre_features(next(iter(cells.values())), cache, projectors)
        baseline = float(cells[fixed_action]["payoffs"]["joint_utility"])
        for action, row in cells.items():
            output.append({
                "features": values,
                "action": action,
                "target": float(row["payoffs"]["joint_utility"]) - baseline,
                "weight": 1.0,
                "group": int(index),
            })
    return output


def a_anticipation_examples(game, cache, projectors):
    """Train P's gold-free pre-report belief about A's conditional response."""
    output = []
    fixed_a = "A-FALSIFY"
    for index, cells in game.items():
        for p_action in P_ACTIONS:
            context = row_for_p(cells, p_action)
            values = anticipation_features(context, cache, projectors)
            baseline = float(cells[action_key(p_action, fixed_a)]["payoffs"]["adversary_utility"])
            for a_action in A_ACTIONS:
                row = cells[action_key(p_action, a_action)]
                output.append({
                    "features": values,
                    "action": a_action,
                    "target": float(row["payoffs"]["adversary_utility"]) - baseline,
                    "weight": 1.0,
                    "group": int(index),
                })
    return output


def a_response_examples(game, cache, projectors):
    output = []
    fixed_a = "A-FALSIFY"
    for index, cells in game.items():
        for p_action in P_ACTIONS:
            context = row_for_p(cells, p_action)
            values = a_features(context, cache, projectors)
            baseline = float(cells[action_key(p_action, fixed_a)]["payoffs"]["adversary_utility"])
            for a_action in A_ACTIONS:
                row = cells[action_key(p_action, a_action)]
                output.append({
                    "features": values,
                    "action": a_action,
                    "target": float(row["payoffs"]["adversary_utility"]) - baseline,
                    "weight": 1.0,
                    "group": int(index),
                })
    return output


def joint_guard_examples(game, fixed_action, cache, projectors):
    output = []
    for index, cells in game.items():
        for p_action in P_ACTIONS:
            context = row_for_p(cells, p_action)
            values = a_features(context, cache, projectors)
            baseline = float(
                cells[action_key(p_action, "A-FALSIFY")]["payoffs"]["joint_utility"]
            )
            for a_action in A_ACTIONS:
                row = cells[action_key(p_action, a_action)]
                output.append({
                    "features": values,
                    "action": a_action,
                    "target": float(row["payoffs"]["joint_utility"]) - baseline,
                    "weight": 1.0,
                    "group": int(index),
                })
    return output


def training_examples(game, fixed_action, cache, projectors):
    return {
        "p_cell": p_cell_examples(game, fixed_action, cache, projectors),
        "pre_joint_cell": pre_joint_cell_examples(
            game, fixed_action, cache, projectors,
        ),
        "a_anticipation": a_anticipation_examples(game, cache, projectors),
        "a_response": a_response_examples(game, cache, projectors),
        "joint_guard": joint_guard_examples(game, fixed_action, cache, projectors),
    }


def fit_models(train, fixed_action, cache, projectors):
    examples = training_examples(train, fixed_action, cache, projectors)
    return {
        name: fit_action_value_cv(
            examples[name], actions, feature_names, ALPHAS, folds=FOLDS,
        )
        for name, (actions, feature_names) in MODEL_SPECS.items()
    }


def sequential_trace(cells, models, cache, projectors):
    """Predict both stages; P's decision never reads a P report."""
    before = pre_features(next(iter(cells.values())), cache, projectors)
    p_cell_values = models["p_cell"].predict(before)
    pre_joint_cell_values = models["pre_joint_cell"].predict(before)
    anticipated_a_values_by_p = {}
    anticipated_a_probabilities_by_p = {}
    expected_p_values = {}
    expected_joint_values = {}
    for p_action in P_ACTIONS:
        context = row_for_p(cells, p_action)
        anticipated = anticipation_features(context, cache, projectors)
        a_values = models["a_anticipation"].predict(anticipated)
        a_probabilities = softmax(a_values, A_TEMPERATURE)
        anticipated_a_values_by_p[p_action] = a_values
        anticipated_a_probabilities_by_p[p_action] = a_probabilities
        expected_p_values[p_action] = sum(
            a_probabilities[a_action]
            * p_cell_values[action_key(p_action, a_action)]
            for a_action in A_ACTIONS
        )
        expected_joint_values[p_action] = sum(
            a_probabilities[a_action]
            * pre_joint_cell_values[action_key(p_action, a_action)]
            for a_action in A_ACTIONS
        )
    p_probabilities = softmax(expected_p_values, P_TEMPERATURE)
    p_action = max(sorted(P_ACTIONS), key=lambda value: p_probabilities[value])
    expected_p = sum(
        p_probabilities[action] * expected_p_values[action]
        for action in P_ACTIONS
    )
    # These follower predictions are cached for OOF margin evaluation, but
    # they do not feed back into P's action above. At deployment only the
    # branch for the already-deployed P action needs to be computed.
    followers = {}
    for candidate_p in P_ACTIONS:
        after_p = a_features(row_for_p(cells, candidate_p), cache, projectors)
        a_values = models["a_response"].predict(after_p)
        a_probabilities = softmax(a_values, A_TEMPERATURE)
        followers[candidate_p] = {
            "a_relative_values": a_values,
            "a_probabilities": a_probabilities,
            "a_candidate": max(
                sorted(A_ACTIONS), key=lambda value: a_probabilities[value],
            ),
            "a_joint_relative_values": models["joint_guard"].predict(after_p),
        }
    return {
        "leader_candidate_p_action": p_action,
        "p_probabilities": p_probabilities,
        "p_expected_values_after_anticipated_a_response": expected_p_values,
        "anticipated_joint_values_by_p": expected_joint_values,
        "anticipated_a_probabilities_by_p": anticipated_a_probabilities_by_p,
        "anticipated_a_relative_values_by_p": anticipated_a_values_by_p,
        "predicted_p_cell_relative_values": p_cell_values,
        "predicted_pre_joint_cell_relative_values": pre_joint_cell_values,
        "followers_by_p": followers,
        "p_regret": max(expected_p_values.values()) - expected_p,
    }


def fold_models(examples, fitted, fold, folds):
    return {
        name: ActionValueModel(actions, feature_names, fitted[name].alpha).fit([
            row for row in examples[name] if int(row["group"]) % folds != fold
        ])
        for name, (actions, feature_names) in MODEL_SPECS.items()
    }


def oof_traces(train, fitted, fixed_action, cache, projectors, folds=FOLDS):
    group_ids = sorted(train)
    folds = min(int(folds), len(group_ids))
    examples = training_examples(train, fixed_action, cache, projectors)
    output = {}
    for fold in range(folds):
        models = fold_models(examples, fitted, fold, folds)
        for index in group_ids:
            if int(index) % folds == fold:
                output[index] = sequential_trace(train[index], models, cache, projectors)
    return output


def full_traces(game, models, cache, projectors):
    return {
        index: sequential_trace(cells, models, cache, projectors)
        for index, cells in game.items()
    }


def guarded_select(game, base_traces, fixed_action, p_margin, a_margin):
    rows, traces = [], []
    fixed_p, fixed_a = fixed_action.split("|", 1)
    for index, cells in sorted(game.items()):
        trace = dict(base_traces[index])
        p_candidate = trace["leader_candidate_p_action"]
        p_gain = float(
            trace["anticipated_joint_values_by_p"][p_candidate]
            - trace["anticipated_joint_values_by_p"][fixed_p]
        )
        deployed_p = p_candidate if p_candidate != fixed_p and p_gain > p_margin else fixed_p
        follower = trace["followers_by_p"][deployed_p]
        a_candidate = follower["a_candidate"]
        a_gain = float(follower["a_joint_relative_values"][a_candidate])
        deployed_a = a_candidate if a_candidate != fixed_a and a_gain > a_margin else fixed_a
        candidate = action_key(deployed_p, a_candidate)
        selected = action_key(deployed_p, deployed_a)
        a_values = follower["a_relative_values"]
        a_probabilities = follower["a_probabilities"]
        expected_a = sum(a_probabilities[action] * a_values[action] for action in A_ACTIONS)
        trace.update({
            "index": int(index),
            "fixed_reference_cell": fixed_action,
            "p_gain_margin": float(p_margin),
            "a_gain_margin": float(a_margin),
            "predicted_p_stage_joint_gain": p_gain,
            "predicted_a_stage_joint_gain": a_gain,
            "p_guard_switched_from_fixed": deployed_p != fixed_p,
            "a_guard_switched_from_fixed": deployed_a != fixed_a,
            "follower_candidate_a_action": a_candidate,
            "sequential_candidate_cell": candidate,
            "guard_switched_from_fixed": selected != fixed_action,
            "selected_cell": selected,
            "deployed_p_action": deployed_p,
            "deployed_a_action": deployed_a,
            "selected_a_relative_values": a_values,
            "selected_a_probabilities": a_probabilities,
            "a_regret": max(a_values.values()) - expected_a,
        })
        rows.append(cells[selected])
        traces.append(trace)
    return rows, traces


def task_safe(checks):
    return all(checks[key] for key in (
        "accuracy_safe", "macro_f1_safe", "evidence_f1_safe", "fever_safe",
        "mean_p_regret_bounded", "mean_a_regret_bounded",
    ))


def _actual_best(values):
    return max(sorted(values), key=lambda action: values[action])


def routing_diagnostics(game, rows, traces, fixed_action):
    candidate_counts = Counter()
    selected_counts = Counter()
    p_candidate_counts = Counter()
    a_candidate_counts = Counter()
    p_best_counts = Counter()
    a_best_counts = Counter()
    switches = positive_switches = p_stage_switches = a_stage_switches = 0
    p_best_correct = 0
    anticipated_a_correct = anticipated_a_contexts = 0
    selected_a_correct = sequential_cell_correct = 0
    realized_total = joint_oracle_total = 0.0
    for row, trace in zip(rows, traces):
        cells = game[int(row["index"])]
        candidate = trace["sequential_candidate_cell"]
        selected = trace["selected_cell"]
        candidate_counts[candidate] += 1
        selected_counts[selected] += 1
        p_candidate_counts[trace["leader_candidate_p_action"]] += 1
        a_candidate_counts[trace["follower_candidate_a_action"]] += 1
        p_stage_switches += bool(trace["p_guard_switched_from_fixed"])
        a_stage_switches += bool(trace["a_guard_switched_from_fixed"])

        actual_a_best = {}
        for p_action in P_ACTIONS:
            a_values = {
                a_action: float(cells[action_key(p_action, a_action)]["payoffs"]["adversary_utility"])
                for a_action in A_ACTIONS
            }
            best_a = _actual_best(a_values)
            actual_a_best[p_action] = best_a
            a_best_counts[action_key(p_action, best_a)] += 1
            anticipated_a = _actual_best(
                trace["anticipated_a_relative_values_by_p"][p_action]
            )
            anticipated_a_correct += anticipated_a == best_a
            anticipated_a_contexts += 1
        actual_p_values = {
            p_action: float(cells[action_key(p_action, actual_a_best[p_action])]["payoffs"]["proposer_utility"])
            for p_action in P_ACTIONS
        }
        best_p = _actual_best(actual_p_values)
        p_best_counts[best_p] += 1
        p_best_correct += trace["leader_candidate_p_action"] == best_p
        sequential_cell = action_key(best_p, actual_a_best[best_p])
        sequential_cell_correct += candidate == sequential_cell
        deployed_p = trace["deployed_p_action"]
        predicted_selected_a = _actual_best(trace["selected_a_relative_values"])
        selected_a_correct += predicted_selected_a == actual_a_best[deployed_p]

        fixed_value = float(cells[fixed_action]["payoffs"]["joint_utility"])
        actual_joint = {
            action: float(value["payoffs"]["joint_utility"]) - fixed_value
            for action, value in cells.items()
        }
        joint_best = _actual_best(actual_joint)
        selected_gain = actual_joint[selected]
        realized_total += selected_gain
        joint_oracle_total += actual_joint[joint_best]
        if selected != fixed_action:
            switches += 1
            positive_switches += selected_gain > 1.0e-12
    claims = max(1, len(rows))
    return {
        "claims": len(rows),
        "sequential_candidate_cell_counts": dict(candidate_counts),
        "deployed_cell_counts": dict(selected_counts),
        "p_candidate_action_counts": dict(p_candidate_counts),
        "a_candidate_action_counts": dict(a_candidate_counts),
        "actual_p_best_response_counts": dict(p_best_counts),
        "actual_a_best_response_by_p_counts": dict(a_best_counts),
        "p_best_response_accuracy": p_best_correct / claims,
        "anticipated_a_best_response_accuracy": (
            anticipated_a_correct / max(1, anticipated_a_contexts)
        ),
        "post_p_a_best_response_accuracy": selected_a_correct / claims,
        "sequential_cell_accuracy": sequential_cell_correct / claims,
        "p_stage_switches": p_stage_switches,
        "a_stage_switches": a_stage_switches,
        "switches": switches,
        "positive_switches": positive_switches,
        "positive_switch_precision": positive_switches / max(1, switches),
        "mean_realized_joint_gain_over_fixed": realized_total / claims,
        "mean_joint_oracle_gain_over_fixed": joint_oracle_total / claims,
        "joint_oracle_gain_captured": (
            realized_total / joint_oracle_total if joint_oracle_total > 1.0e-12 else 0.0
        ),
        "gold_used_only_for_post_selection_diagnostics": True,
    }


def select_margins(train, base_traces, fixed_action, fixed_metrics):
    candidates = []
    for p_margin in GAIN_MARGINS:
        for a_margin in GAIN_MARGINS:
            rows, traces = guarded_select(
                train, base_traces, fixed_action, p_margin, a_margin,
            )
            metrics = evaluate(rows)
            checks = safety(metrics, fixed_metrics, traces)
            candidates.append({
                "p_margin": p_margin,
                "a_margin": a_margin,
                "rows": rows,
                "traces": traces,
                "metrics": metrics,
                "checks": checks,
                "routing": routing_diagnostics(train, rows, traces, fixed_action),
                "task_safe": task_safe(checks),
            })
    safe = [value for value in candidates if value["task_safe"]]
    selected = max(safe or candidates, key=lambda value: (
        value["metrics"]["mean_joint_utility"],
        value["metrics"]["macro_f1"],
        value["metrics"]["fever_joint"],
        value["metrics"]["evidence_f1"],
        value["p_margin"] + value["a_margin"],
    ))
    audit = [{
        "p_margin": value["p_margin"],
        "a_margin": value["a_margin"],
        "metrics": {key: value["metrics"][key] for key in TASK_KEYS},
        "checks": value["checks"],
        "task_safe": value["task_safe"],
        "routing": value["routing"],
    } for value in candidates]
    return selected, audit


def main():
    args = parse_args()
    train = groups(load_jsonl(args.train))
    valid = groups(load_jsonl(args.valid))
    if not train or not valid:
        raise RuntimeError("Complete V11.3 gated 2x2 games are required")
    cache = SemanticCache.load(args.embeddings)
    projectors = fit_projectors(all_rows(train), cache)
    save_projectors(args.projector, projectors)

    fixed_action, fixed_means = best_fixed_action(train)
    models = fit_models(train, fixed_action, cache, projectors)
    train_base_traces = oof_traces(train, models, fixed_action, cache, projectors)
    valid_base_traces = full_traces(valid, models, cache, projectors)
    train_fixed_rows = [cells[fixed_action] for cells in train.values()]
    valid_fixed_rows = [cells[fixed_action] for cells in valid.values()]
    train_fixed = evaluate(train_fixed_rows)
    valid_fixed = evaluate(valid_fixed_rows)

    train_selected, margin_candidates = select_margins(
        train, train_base_traces, fixed_action, train_fixed,
    )
    p_margin = train_selected["p_margin"]
    a_margin = train_selected["a_margin"]
    valid_rows, valid_traces = guarded_select(
        valid, valid_base_traces, fixed_action, p_margin, a_margin,
    )
    train_dynamic = train_selected["metrics"]
    train_traces = train_selected["traces"]
    valid_dynamic = evaluate(valid_rows)
    train_checks = safety(train_dynamic, train_fixed, train_traces)
    valid_checks = safety(valid_dynamic, valid_fixed, valid_traces)

    correction = json.loads(Path(args.correction_summary).read_text())
    correction_safe = bool(
        correction["train_oof"]["correction_gate_safe"]
        and correction["validation"]["correction_gate_safe"]
    )
    ready = all(train_checks.values()) and all(valid_checks.values()) and correction_safe
    summary = {
        "schema_version": SCHEMA_VERSION,
        "router_change_only": True,
        "no_llm_generation_or_recollection": True,
        "test_not_run": True,
        "game_form": "sequential P leader then observable-report-conditioned A follower",
        "solution_concept": "stagewise logit response with P anticipating A mixed response",
        "p_router_information": "claim and nonleaking evidence pool only",
        "a_router_information": "claim, pool, selected P strategy, and actual P report",
        "gold_hidden_from_all_router_features": True,
        "gold_used_for_train_payoff_targets_and_offline_diagnostics_only": True,
        "semantic_backbone_frozen": True,
        "semantic_projection_fitted_on_train_only": True,
        "clean_train_claims": len(train),
        "clean_validation_claims": len(valid),
        "fixed_reference_cell": fixed_action,
        "train_mean_joint_utility_by_cell": fixed_means,
        "empirical_train_payoff_matrix": empirical_matrix(train),
        "models": {name: model.to_dict() for name, model in models.items()},
        "router_cv": {name: model.cv_diagnostics for name, model in models.items()},
        "train_oof_margin_selection": {
            "selected_p_margin": p_margin,
            "selected_a_margin": a_margin,
            "selection_data": "grouped_train_oof_only",
            "candidates": margin_candidates,
        },
        "train_fixed": train_fixed,
        "train_oof_dynamic": train_dynamic,
        "train_oof_dynamic_minus_fixed": deltas(train_dynamic, train_fixed),
        "train_oof_routing": routing_diagnostics(
            train, train_selected["rows"], train_traces, fixed_action,
        ),
        "train_oof_checks": train_checks,
        "validation_fixed": valid_fixed,
        "validation_dynamic": valid_dynamic,
        "validation_dynamic_minus_fixed": deltas(valid_dynamic, valid_fixed),
        "validation_routing": routing_diagnostics(
            valid, valid_rows, valid_traces, fixed_action,
        ),
        "validation_checks": valid_checks,
        "correction_gate_remains_safe": correction_safe,
        "ready_for_test_candidate": ready,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "sequential_observable_report_logit_game",
        "p_actions": list(P_ACTIONS),
        "a_actions": list(A_ACTIONS),
        "p_temperature": P_TEMPERATURE,
        "a_temperature": A_TEMPERATURE,
        "fixed_reference_cell": fixed_action,
        "p_joint_gain_margin": p_margin,
        "a_joint_gain_margin": a_margin,
        "p_feature_names": list(P_FEATURE_NAMES),
        "p_anticipation_feature_names": list(P_ANTICIPATION_FEATURE_NAMES),
        "a_feature_names": list(A_FEATURE_NAMES),
        "models": {name: model.to_dict() for name, model in models.items()},
        "validation_checks": valid_checks,
        "ready_for_test": ready,
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_selected_records.json", valid_rows)
    write_json(artifact / "validation_traces.json", valid_traces)
    print(json.dumps({
        "fixed_reference_cell": fixed_action,
        "selected_p_margin": p_margin,
        "selected_a_margin": a_margin,
        "train_oof_dynamic_minus_fixed": summary["train_oof_dynamic_minus_fixed"],
        "train_oof_routing": summary["train_oof_routing"],
        "validation_dynamic_minus_fixed": summary["validation_dynamic_minus_fixed"],
        "validation_routing": summary["validation_routing"],
        "train_oof_checks": train_checks,
        "validation_checks": valid_checks,
        "correction_gate_remains_safe": correction_safe,
        "ready_for_test_candidate": ready,
    }, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()
