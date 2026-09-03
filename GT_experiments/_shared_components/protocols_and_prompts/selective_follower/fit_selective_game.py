"""Fit an enhanced correction gate and selective P-then-A dynamic game."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v11_independent_debate.fit_game import (
    action_key,
    evaluate,
    groups,
)
from game_theory_experiments_v11_5_sequential_router.semantic_features import (
    SemanticCache,
    a_features,
    fit_projectors,
    pre_features,
    save_projectors,
    A_FEATURE_NAMES,
    P_FEATURE_NAMES,
)

from . import SCHEMA_VERSION
from .config import (
    A_ACTIONS,
    ALPHAS,
    ARTIFACT_DIR,
    FOLDS,
    MAX_TASK_LOSS,
    MIN_GATE_VALID_PRECISION,
    MIN_GATE_VALID_USEFUL,
    MIN_ROUTER_SWITCH_PRECISION,
    MIN_ROUTER_SWITCH_SHARE,
    P_ACTIONS,
    ROLLOUT_DIR,
    ROUTER_MARGINS,
    TRAIN_RAW,
    VALID_RAW,
)
from .gate import (
    apply_all as apply_gate_all,
    audit as gate_audit,
    fit_model as fit_gate_model,
    full_predictions as gate_full_predictions,
    oof_predictions as gate_oof_predictions,
    select_margin as select_gate_margin,
)


DELTA_ACTION = "DELTA"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(TRAIN_RAW))
    parser.add_argument("--valid", default=str(VALID_RAW))
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--output-dir", default=str(ROLLOUT_DIR))
    return parser.parse_args()


def fold_for(index, folds=FOLDS):
    return int(index) % int(folds)


def row_for(cells, p_action, a_action):
    return cells[action_key(p_action, a_action)]


def representative_for_p(cells, p_action):
    return row_for(cells, p_action, A_ACTIONS[0])


def all_rows(game):
    return [row for cells in game.values() for row in cells.values()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    for row in rows:
        append_jsonl(path, row)


def one_delta_model(examples, feature_names):
    return fit_action_value_cv(
        examples, (DELTA_ACTION,), feature_names, ALPHAS, folds=FOLDS,
    )


def delta_examples(game, cache, projectors, payoff_key):
    output = []
    for index, cells in sorted(game.items()):
        for p_action in P_ACTIONS:
            context = representative_for_p(cells, p_action)
            falsify = row_for(cells, p_action, "A-FALSIFY")
            boundary = row_for(cells, p_action, "A-BOUNDARY")
            output.append({
                "features": a_features(context, cache, projectors),
                "action": DELTA_ACTION,
                "target": float(falsify["payoffs"][payoff_key])
                - float(boundary["payoffs"][payoff_key]),
                "weight": 1.0,
                "group": int(index),
                "key": f"{int(index)}|{p_action}",
            })
    return output


def oof_delta_predictions(examples, feature_names, alpha):
    groups_present = {int(value["group"]) for value in examples}
    folds = min(FOLDS, len(groups_present))
    output = {}
    for fold in range(folds):
        training = [value for value in examples if fold_for(value["group"], folds) != fold]
        model = ActionValueModel((DELTA_ACTION,), feature_names, alpha).fit(training)
        for value in examples:
            if fold_for(value["group"], folds) == fold:
                output[value["key"]] = model.predict(value["features"])[DELTA_ACTION]
    return output


def full_delta_predictions(game, cache, projectors, model):
    output = {}
    for index, cells in sorted(game.items()):
        for p_action in P_ACTIONS:
            values = a_features(representative_for_p(cells, p_action), cache, projectors)
            output[f"{int(index)}|{p_action}"] = model.predict(values)[DELTA_ACTION]
    return output


def best_fixed_cell(game):
    means = {}
    for cell in (action_key(p, a) for p in P_ACTIONS for a in A_ACTIONS):
        means[cell] = sum(
            float(cells[cell]["payoffs"]["joint_utility"]) for cells in game.values()
        ) / max(1, len(game))
    return max(sorted(means), key=lambda key: means[key]), means


def choose_a_action(self_delta, joint_delta, fixed_a, margin):
    candidate = "A-FALSIFY" if self_delta > 0.0 else "A-BOUNDARY"
    if candidate == fixed_a:
        return candidate, candidate, 0.0
    joint_gain = joint_delta if candidate == "A-FALSIFY" else -joint_delta
    deployed = candidate if joint_gain > margin else fixed_a
    return candidate, deployed, joint_gain


def a_policy_audit(game, self_predictions, joint_predictions, fixed_a, margin):
    counts = Counter()
    self_gain = joint_gain = 0.0
    selected = {}
    for index, cells in sorted(game.items()):
        for p_action in P_ACTIONS:
            key = f"{int(index)}|{p_action}"
            candidate, deployed, predicted_joint_gain = choose_a_action(
                self_predictions[key], joint_predictions[key], fixed_a, margin,
            )
            selected[key] = deployed
            counts[f"candidate_{candidate}"] += 1
            counts[f"deployed_{deployed}"] += 1
            if deployed == fixed_a:
                continue
            counts["switches"] += 1
            fixed = row_for(cells, p_action, fixed_a)
            chosen = row_for(cells, p_action, deployed)
            actual_self = float(chosen["payoffs"]["adversary_utility"]) - float(fixed["payoffs"]["adversary_utility"])
            actual_joint = float(chosen["payoffs"]["joint_utility"]) - float(fixed["payoffs"]["joint_utility"])
            self_gain += actual_self
            joint_gain += actual_joint
            counts["positive_self_switches"] += actual_self > 1e-12
            counts["positive_joint_switches"] += actual_joint > 1e-12
            counts["harmful_joint_switches"] += actual_joint < -1e-12
    contexts = max(1, len(game) * len(P_ACTIONS))
    switches = counts["switches"]
    audit = {
        "contexts": contexts,
        **dict(counts),
        "switch_share": switches / contexts,
        "positive_self_switch_precision": counts["positive_self_switches"] / max(1, switches),
        "positive_joint_switch_precision": counts["positive_joint_switches"] / max(1, switches),
        "mean_self_gain_per_context": self_gain / contexts,
        "mean_joint_gain_per_context": joint_gain / contexts,
        "both_a_actions_deployed": bool(
            counts["deployed_A-FALSIFY"] and counts["deployed_A-BOUNDARY"]
        ),
        "predictions_are_gold_free": True,
    }
    audit["dynamic_safe"] = bool(
        audit["switch_share"] >= MIN_ROUTER_SWITCH_SHARE
        and audit["positive_joint_switch_precision"] >= MIN_ROUTER_SWITCH_PRECISION
        and audit["mean_joint_gain_per_context"] > 0.0
        and audit["both_a_actions_deployed"]
    )
    return selected, audit


def select_a_margin(game, self_predictions, joint_predictions, fixed_a):
    candidates = []
    for margin in ROUTER_MARGINS:
        selected, audit = a_policy_audit(
            game, self_predictions, joint_predictions, fixed_a, margin,
        )
        candidates.append({"margin": margin, "selected": selected, "audit": audit})
    safe = [value for value in candidates if value["audit"]["dynamic_safe"]]
    if safe:
        chosen = max(safe, key=lambda value: (
            value["audit"]["mean_joint_gain_per_context"],
            value["audit"]["mean_self_gain_per_context"],
            value["audit"]["positive_joint_switch_precision"],
            value["margin"],
        ))
    else:
        chosen = next(value for value in candidates if value["margin"] >= 1e8)
    return chosen, [{"margin": value["margin"], **value["audit"]} for value in candidates]


def p_examples(game, a_selected, cache, projectors, payoff_key):
    output = []
    for index, cells in sorted(game.items()):
        values = pre_features(next(iter(cells.values())), cache, projectors)
        for p_action in P_ACTIONS:
            a_action = a_selected[f"{int(index)}|{p_action}"]
            row = row_for(cells, p_action, a_action)
            output.append({
                "features": values,
                "action": p_action,
                "target": float(row["payoffs"][payoff_key]),
                "weight": 1.0,
                "group": int(index),
            })
    return output


def oof_action_predictions(examples, actions, feature_names, alpha):
    group_ids = {int(value["group"]) for value in examples}
    folds = min(FOLDS, len(group_ids))
    output = {}
    for fold in range(folds):
        training = [value for value in examples if fold_for(value["group"], folds) != fold]
        model = ActionValueModel(actions, feature_names, alpha).fit(training)
        held_groups = sorted({
            int(value["group"]) for value in examples if fold_for(value["group"], folds) == fold
        })
        by_group = {int(value["group"]): value["features"] for value in examples}
        for group in held_groups:
            output[group] = model.predict(by_group[group])
    return output


def full_p_predictions(game, cache, projectors, self_model, joint_model):
    output = {}
    for index, cells in sorted(game.items()):
        values = pre_features(next(iter(cells.values())), cache, projectors)
        output[int(index)] = {
            "self": self_model.predict(values),
            "joint": joint_model.predict(values),
        }
    return output


def task_checks(dynamic, fixed):
    return {
        "joint_utility_beats_fixed": dynamic["mean_joint_utility"] > fixed["mean_joint_utility"] + 1e-12,
        "accuracy_safe": dynamic["accuracy"] >= fixed["accuracy"] - MAX_TASK_LOSS,
        "macro_f1_safe": dynamic["macro_f1"] >= fixed["macro_f1"] - MAX_TASK_LOSS,
        "evidence_f1_safe": dynamic["evidence_f1"] >= fixed["evidence_f1"] - MAX_TASK_LOSS,
        "fever_safe": dynamic["fever_joint"] >= fixed["fever_joint"] - MAX_TASK_LOSS,
    }


def metric_delta(dynamic, fixed):
    return {key: dynamic[key] - fixed[key] for key in (
        "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
        "evidence_f1", "fever_joint", "mean_joint_utility",
    )}


def deploy_game(
    game, p_predictions, a_self_predictions, a_joint_predictions,
    fixed_cell, a_margin, p_margin,
):
    fixed_p, fixed_a = fixed_cell.split("|", 1)
    rows = []
    traces = []
    for index, cells in sorted(game.items()):
        prediction = p_predictions[int(index)]
        p_candidate = max(sorted(P_ACTIONS), key=lambda value: prediction["self"][value])
        predicted_joint_gain = (
            float(prediction["joint"][p_candidate]) - float(prediction["joint"][fixed_p])
        )
        deployed_p = (
            p_candidate
            if p_candidate != fixed_p and predicted_joint_gain > p_margin
            else fixed_p
        )
        a_key = f"{int(index)}|{deployed_p}"
        a_candidate, deployed_a, predicted_a_joint_gain = choose_a_action(
            a_self_predictions[a_key], a_joint_predictions[a_key], fixed_a, a_margin,
        )
        selected_cell = action_key(deployed_p, deployed_a)
        selected = cells[selected_cell]
        fixed = cells[fixed_cell]
        realised = float(selected["payoffs"]["joint_utility"]) - float(fixed["payoffs"]["joint_utility"])
        rows.append(selected)
        traces.append({
            "index": int(index),
            "p_candidate": p_candidate,
            "deployed_p": deployed_p,
            "predicted_p_joint_gain": predicted_joint_gain,
            "a_candidate": a_candidate,
            "deployed_a": deployed_a,
            "predicted_a_joint_gain": predicted_a_joint_gain,
            "selected_cell": selected_cell,
            "p_switched": deployed_p != fixed_p,
            "a_switched": deployed_a != fixed_a,
            "realised_joint_gain_over_fixed": realised,
        })
    return rows, traces


def routing_audit(traces, fixed_cell):
    fixed_p, fixed_a = fixed_cell.split("|", 1)
    counts = Counter()
    total_gain = 0.0
    for trace in traces:
        counts[f"cell_{trace['selected_cell']}"] += 1
        counts[f"p_{trace['deployed_p']}"] += 1
        counts[f"a_{trace['deployed_a']}"] += 1
        counts["p_switches"] += trace["p_switched"]
        counts["a_switches"] += trace["a_switched"]
        switched = trace["p_switched"] or trace["a_switched"]
        counts["switches"] += switched
        counts["positive_switches"] += switched and trace["realised_joint_gain_over_fixed"] > 1e-12
        counts["harmful_switches"] += switched and trace["realised_joint_gain_over_fixed"] < -1e-12
        total_gain += trace["realised_joint_gain_over_fixed"]
    claims = max(1, len(traces))
    output = {
        "claims": len(traces),
        **dict(counts),
        "p_switch_share": counts["p_switches"] / claims,
        "a_switch_share": counts["a_switches"] / claims,
        "positive_switch_precision": counts["positive_switches"] / max(1, counts["switches"]),
        "mean_realised_joint_gain_over_fixed": total_gain / claims,
        "both_players_dynamic": bool(
            counts["p_switches"] >= math.ceil(MIN_ROUTER_SWITCH_SHARE * claims)
            and counts["a_switches"] >= math.ceil(MIN_ROUTER_SWITCH_SHARE * claims)
            and counts[f"p_{fixed_p}"] and counts[f"a_{fixed_a}"]
        ),
    }
    return output


def select_p_margin(
    game, p_predictions, a_self_predictions, a_joint_predictions,
    fixed_cell, a_margin, fixed_metrics,
):
    candidates = []
    for margin in ROUTER_MARGINS:
        rows, traces = deploy_game(
            game, p_predictions, a_self_predictions, a_joint_predictions,
            fixed_cell, a_margin, margin,
        )
        metrics = evaluate(rows)
        checks = task_checks(metrics, fixed_metrics)
        routing = routing_audit(traces, fixed_cell)
        safe = bool(
            all(checks.values())
            and routing["both_players_dynamic"]
            and routing["positive_switch_precision"] >= MIN_ROUTER_SWITCH_PRECISION
        )
        candidates.append({
            "margin": margin, "rows": rows, "traces": traces,
            "metrics": metrics, "checks": checks, "routing": routing,
            "safe": safe,
        })
    safe = [value for value in candidates if value["safe"]]
    if safe:
        selected = max(safe, key=lambda value: (
            value["metrics"]["mean_joint_utility"],
            value["metrics"]["macro_f1"],
            value["metrics"]["evidence_f1"],
            value["margin"],
        ))
    else:
        selected = next(value for value in candidates if value["margin"] >= 1e8)
    return selected, [{
        "margin": value["margin"], "metrics": value["metrics"],
        "checks": value["checks"], "routing": value["routing"],
        "safe": value["safe"],
    } for value in candidates]


def main():
    args = parse_args()
    raw_train = load_jsonl(args.train)
    raw_valid = load_jsonl(args.valid)
    if not raw_train or not raw_valid:
        raise RuntimeError("Complete V11.6.2 raw train and validation games are required")

    # Stage 1: correction acceptance, selected only on grouped train OOF.
    gate_model = fit_gate_model(raw_train)
    gate_train_predictions = gate_oof_predictions(raw_train, gate_model.alpha)
    gate_selected, gate_candidates = select_gate_margin(raw_train, gate_train_predictions)
    gate_margin = gate_selected["margin"]
    gated_train_rows = gate_selected["rows"]
    gate_valid_predictions = gate_full_predictions(raw_valid, gate_model)
    gated_valid_rows = apply_gate_all(raw_valid, gate_valid_predictions, gate_margin)
    train_gate_audit = gate_audit(gated_train_rows)
    valid_gate_audit = gate_audit(gated_valid_rows)

    output_dir = Path(args.output_dir)
    write_rows(output_dir / "train_gated_game.jsonl", gated_train_rows)
    write_rows(output_dir / "valid_gated_game.jsonl", gated_valid_rows)
    train = groups(gated_train_rows)
    valid = groups(gated_valid_rows)

    # Stage 2: A maximises its payoff, subject to a predicted joint-payoff guard.
    cache = SemanticCache.load(args.embeddings)
    projectors = fit_projectors(all_rows(train), cache)
    artifact_dir = Path(args.artifact_dir)
    save_projectors(artifact_dir / "train_semantic_projectors.pkl", projectors)
    fixed_cell, fixed_means = best_fixed_cell(train)
    fixed_p, fixed_a = fixed_cell.split("|", 1)

    a_self_examples = delta_examples(train, cache, projectors, "adversary_utility")
    a_joint_examples = delta_examples(train, cache, projectors, "joint_utility")
    a_self_model = one_delta_model(a_self_examples, A_FEATURE_NAMES)
    a_joint_model = one_delta_model(a_joint_examples, A_FEATURE_NAMES)
    train_a_self = oof_delta_predictions(a_self_examples, A_FEATURE_NAMES, a_self_model.alpha)
    train_a_joint = oof_delta_predictions(a_joint_examples, A_FEATURE_NAMES, a_joint_model.alpha)
    a_selected, a_margin_candidates = select_a_margin(
        train, train_a_self, train_a_joint, fixed_a,
    )
    a_margin = a_selected["margin"]
    train_a_actions = a_selected["selected"]
    valid_a_self = full_delta_predictions(valid, cache, projectors, a_self_model)
    valid_a_joint = full_delta_predictions(valid, cache, projectors, a_joint_model)
    valid_a_actions, valid_a_audit = a_policy_audit(
        valid, valid_a_self, valid_a_joint, fixed_a, a_margin,
    )

    # Stage 3: P anticipates the cross-fitted A policy and maximises its payoff;
    # a separate joint-value model guards the proposed P switch.
    p_self_examples = p_examples(
        train, train_a_actions, cache, projectors, "proposer_utility",
    )
    p_joint_examples = p_examples(
        train, train_a_actions, cache, projectors, "joint_utility",
    )
    p_self_model = fit_action_value_cv(
        p_self_examples, P_ACTIONS, P_FEATURE_NAMES, ALPHAS, folds=FOLDS,
    )
    p_joint_model = fit_action_value_cv(
        p_joint_examples, P_ACTIONS, P_FEATURE_NAMES, ALPHAS, folds=FOLDS,
    )
    train_p_self = oof_action_predictions(
        p_self_examples, P_ACTIONS, P_FEATURE_NAMES, p_self_model.alpha,
    )
    train_p_joint = oof_action_predictions(
        p_joint_examples, P_ACTIONS, P_FEATURE_NAMES, p_joint_model.alpha,
    )
    train_p_predictions = {
        index: {"self": train_p_self[index], "joint": train_p_joint[index]}
        for index in train
    }
    train_fixed_rows = [cells[fixed_cell] for _, cells in sorted(train.items())]
    valid_fixed_rows = [cells[fixed_cell] for _, cells in sorted(valid.items())]
    train_fixed_metrics = evaluate(train_fixed_rows)
    valid_fixed_metrics = evaluate(valid_fixed_rows)
    train_selected, p_margin_candidates = select_p_margin(
        train, train_p_predictions, train_a_self, train_a_joint,
        fixed_cell, a_margin, train_fixed_metrics,
    )
    p_margin = train_selected["margin"]

    valid_p_predictions = full_p_predictions(
        valid, cache, projectors, p_self_model, p_joint_model,
    )
    valid_rows, valid_traces = deploy_game(
        valid, valid_p_predictions, valid_a_self, valid_a_joint,
        fixed_cell, a_margin, p_margin,
    )
    valid_metrics = evaluate(valid_rows)
    valid_checks = task_checks(valid_metrics, valid_fixed_metrics)
    valid_routing = routing_audit(valid_traces, fixed_cell)

    train_ready = bool(
        train_gate_audit["train_effective_and_safe"]
        and train_selected["safe"]
        and a_selected["audit"]["dynamic_safe"]
    )
    validation_ready = bool(
        valid_gate_audit["validation_effective_and_safe"]
        and all(valid_checks.values())
        and valid_routing["both_players_dynamic"]
        and valid_routing["positive_switch_precision"] >= MIN_ROUTER_SWITCH_PRECISION
        and valid_a_audit["dynamic_safe"]
    )
    ready = bool(train_ready and validation_ready)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "offline_only": True,
        "no_llm_recollection": True,
        "test_not_used": True,
        "selection_data": "grouped_train_oof_only",
        "game_form": "P leader anticipates observable-report-conditioned A follower",
        "player_choice_rule": "candidate maximises player utility; joint utility guards deployment",
        "gold_hidden_from_all_deployment_features": True,
        "gold_used_for_train_payoff_targets_and_offline_evaluation_only": True,
        "fixed_reference_cell": fixed_cell,
        "train_mean_joint_utility_by_fixed_cell": fixed_means,
        "correction_gate": {
            "selected_margin": gate_margin,
            "model": gate_model.to_dict(),
            "margin_candidates": gate_candidates,
            "train_oof": train_gate_audit,
            "validation": valid_gate_audit,
        },
        "a_router": {
            "fixed_action": fixed_a,
            "selected_joint_guard_margin": a_margin,
            "self_model": a_self_model.to_dict(),
            "joint_guard_model": a_joint_model.to_dict(),
            "train_margin_candidates": a_margin_candidates,
            "train_oof": a_selected["audit"],
            "validation": valid_a_audit,
        },
        "p_router": {
            "fixed_action": fixed_p,
            "selected_joint_guard_margin": p_margin,
            "self_model": p_self_model.to_dict(),
            "joint_guard_model": p_joint_model.to_dict(),
            "train_margin_candidates": p_margin_candidates,
        },
        "train_fixed": train_fixed_metrics,
        "train_oof_dynamic": train_selected["metrics"],
        "train_oof_dynamic_minus_fixed": metric_delta(train_selected["metrics"], train_fixed_metrics),
        "train_oof_checks": train_selected["checks"],
        "train_oof_routing": train_selected["routing"],
        "validation_fixed": valid_fixed_metrics,
        "validation_dynamic": valid_metrics,
        "validation_dynamic_minus_fixed": metric_delta(valid_metrics, valid_fixed_metrics),
        "validation_checks": valid_checks,
        "validation_routing": valid_routing,
        "train_ready": train_ready,
        "validation_ready": validation_ready,
        "ready_for_test_candidate": ready,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "selective_sequential_player_payoff_game",
        "fixed_reference_cell": fixed_cell,
        "correction_margin": gate_margin,
        "a_joint_guard_margin": a_margin,
        "p_joint_guard_margin": p_margin,
        "correction_model": gate_model.to_dict(),
        "a_self_model": a_self_model.to_dict(),
        "a_joint_model": a_joint_model.to_dict(),
        "p_self_model": p_self_model.to_dict(),
        "p_joint_model": p_joint_model.to_dict(),
        "ready_for_test": ready,
    }
    write_json(artifact_dir / "selection_summary.json", summary)
    write_json(artifact_dir / "policy.json", policy)
    write_json(artifact_dir / "validation_selected_records.json", valid_rows)
    write_json(artifact_dir / "validation_traces.json", valid_traces)
    print(json.dumps({
        "fixed_reference_cell": fixed_cell,
        "correction_margin": gate_margin,
        "train_gate": train_gate_audit,
        "validation_gate": valid_gate_audit,
        "a_margin": a_margin,
        "train_a_routing": a_selected["audit"],
        "validation_a_routing": valid_a_audit,
        "p_margin": p_margin,
        "train_dynamic_minus_fixed": summary["train_oof_dynamic_minus_fixed"],
        "train_routing": train_selected["routing"],
        "validation_dynamic_minus_fixed": summary["validation_dynamic_minus_fixed"],
        "validation_routing": valid_routing,
        "train_ready": train_ready,
        "validation_ready": validation_ready,
        "ready_for_test_candidate": ready,
    }, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()
