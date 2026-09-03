"""Fit typed Gate and asymmetric-risk sequential P/A Routers on V11.7 only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v11_independent_debate.fit_game import action_key, evaluate, groups
from game_theory_experiments_v11_5_sequential_router.semantic_features import (
    A_FEATURE_NAMES,
    P_FEATURE_NAMES,
    SemanticCache,
    a_features,
    fit_projectors,
    pre_features,
    save_projectors,
)

from . import SCHEMA_VERSION
from .config import (
    A_ACTIONS,
    ALPHAS,
    ARTIFACT_DIR,
    FOLDS,
    HARM_MULTIPLIERS,
    MAX_TASK_LOSS,
    MIN_SWITCH_SHARE,
    MIN_TRAIN_SWITCH_PRECISION,
    MIN_VALID_SWITCH_PRECISION,
    P_ACTIONS,
    POSITIVE_BONUSES,
    ROLLOUT_DIR,
    ROUTER_MARGINS,
    TRAIN_RAW,
    VALID_RAW,
)
from .typed_gate import (
    apply_all as apply_gate_all,
    audit as gate_audit,
    fit_models as fit_gate_models,
    full_predictions as gate_full_predictions,
    oof_predictions as gate_oof_predictions,
    select_configuration as select_gate_configuration,
)


MODEL_ACTION = "DELTA"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(TRAIN_RAW))
    parser.add_argument("--valid", default=str(VALID_RAW))
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--output-dir", default=str(ROLLOUT_DIR))
    return parser.parse_args()


def fold_for(value, folds=FOLDS):
    return int(value) % int(folds)


def row_for(cells, p_action, a_action):
    return cells[action_key(p_action, a_action)]


def all_rows(game):
    return [row for cells in game.values() for row in cells.values()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    for row in rows:
        append_jsonl(path, row)


def best_fixed_cell(game):
    means = {}
    for cell in (action_key(p, a) for p in P_ACTIONS for a in A_ACTIONS):
        means[cell] = sum(
            float(cells[cell]["payoffs"]["joint_utility"]) for cells in game.values()
        ) / max(1, len(game))
    return max(sorted(means), key=lambda value: means[value]), means


def one_model(examples, feature_names):
    return fit_action_value_cv(
        examples, (MODEL_ACTION,), feature_names, ALPHAS, folds=FOLDS,
    )


def oof_predictions(examples, feature_names, model):
    groups_present = {int(value["group"]) for value in examples}
    folds = min(FOLDS, len(groups_present))
    output = {}
    for fold in range(folds):
        train = [value for value in examples if fold_for(value["group"], folds) != fold]
        fitted = ActionValueModel((MODEL_ACTION,), feature_names, model.alpha).fit(train)
        for value in examples:
            if fold_for(value["group"], folds) == fold:
                output[value["key"]] = fitted.predict(value["features"])[MODEL_ACTION]
    return output


def target_value(gain, kind):
    if kind == "self":
        return float(gain["self"])
    if kind == "joint":
        return float(gain["joint"])
    if kind == "positive":
        return max(0.0, float(gain["joint"]))
    if kind == "harm":
        return max(0.0, -float(gain["joint"]))
    raise ValueError(kind)


def fit_bundle(examples_by_kind, feature_names):
    models = {kind: one_model(values, feature_names) for kind, values in examples_by_kind.items()}
    oof = {
        kind: oof_predictions(examples_by_kind[kind], feature_names, model)
        for kind, model in models.items()
    }
    predictions = {
        key: {kind: values[key] for kind, values in oof.items()}
        for key in next(iter(oof.values()))
    }
    return models, predictions


def a_examples(game, cache, projectors, fixed_a):
    alternative = next(action for action in A_ACTIONS if action != fixed_a)
    values = {kind: [] for kind in ("self", "joint", "positive", "harm")}
    for index, cells in sorted(game.items()):
        for p_action in P_ACTIONS:
            fixed = row_for(cells, p_action, fixed_a)
            other = row_for(cells, p_action, alternative)
            gain = {
                "self": float(other["payoffs"]["adversary_utility"])
                - float(fixed["payoffs"]["adversary_utility"]),
                "joint": float(other["payoffs"]["joint_utility"])
                - float(fixed["payoffs"]["joint_utility"]),
            }
            feature = a_features(fixed, cache, projectors)
            key = f"{int(index)}|{p_action}"
            for kind in values:
                target = target_value(gain, kind)
                values[kind].append({
                    "features": feature, "action": MODEL_ACTION, "target": target,
                    "weight": 1.0 + 2.0 * min(1.0, abs(gain["joint"])),
                    "group": int(index), "key": key,
                })
    return alternative, values


def full_a_predictions(game, cache, projectors, models, fixed_a):
    output = {}
    for index, cells in sorted(game.items()):
        for p_action in P_ACTIONS:
            feature = a_features(row_for(cells, p_action, fixed_a), cache, projectors)
            output[f"{int(index)}|{p_action}"] = {
                kind: model.predict(feature)[MODEL_ACTION] for kind, model in models.items()
            }
    return output


def risk_score(prediction, positive_bonus, harm_multiplier):
    return (
        float(prediction["self"])
        + float(prediction["joint"])
        + float(positive_bonus) * max(0.0, float(prediction["positive"]))
        - float(harm_multiplier) * max(0.0, float(prediction["harm"]))
    )


def select_a_actions(
    game, predictions, fixed_a, alternative, positive_bonus, harm_multiplier, margin,
):
    selected, traces = {}, []
    for index, cells in sorted(game.items()):
        for p_action in P_ACTIONS:
            key = f"{int(index)}|{p_action}"
            prediction = predictions[key]
            score = risk_score(prediction, positive_bonus, harm_multiplier)
            action = alternative if score > margin else fixed_a
            fixed = row_for(cells, p_action, fixed_a)
            chosen = row_for(cells, p_action, action)
            traces.append({
                "key": key, "index": int(index), "p_action": p_action,
                "action": action, "switched": action != fixed_a,
                "risk_score": score,
                "realised_self_gain": float(chosen["payoffs"]["adversary_utility"])
                - float(fixed["payoffs"]["adversary_utility"]),
                "realised_joint_gain": float(chosen["payoffs"]["joint_utility"])
                - float(fixed["payoffs"]["joint_utility"]),
            })
            selected[key] = action
    return selected, traces


def switch_audit(traces, player):
    switched = [value for value in traces if value["switched"]]
    positive = sum(value["realised_joint_gain"] > 1e-12 for value in switched)
    harmful = sum(value["realised_joint_gain"] < -1e-12 for value in switched)
    joint_total = sum(value["realised_joint_gain"] for value in traces)
    self_key = "realised_self_gain"
    self_total = sum(value[self_key] for value in traces)
    losses = sorted(
        (-value["realised_joint_gain"] for value in switched if value["realised_joint_gain"] < 0),
        reverse=True,
    )
    counts = Counter(value["action"] for value in traces)
    return {
        "player": player, "contexts": len(traces), "action_counts": dict(counts),
        "switches": len(switched), "switch_share": len(switched) / max(1, len(traces)),
        "positive_switches": positive, "harmful_switches": harmful,
        "positive_switch_precision": positive / max(1, positive + harmful),
        "mean_self_gain_per_context": self_total / max(1, len(traces)),
        "mean_joint_gain_per_context": joint_total / max(1, len(traces)),
        "worst_joint_switch_loss": losses[0] if losses else 0.0,
        "top5_joint_switch_loss": sum(losses[:5]),
        "both_actions_deployed": len(counts) == 2,
    }


def select_a_configuration(game, predictions, fixed_a, alternative):
    candidates = []
    for positive_bonus in POSITIVE_BONUSES:
        for harm_multiplier in HARM_MULTIPLIERS:
            for margin in ROUTER_MARGINS:
                selected, traces = select_a_actions(
                    game, predictions, fixed_a, alternative,
                    positive_bonus, harm_multiplier, margin,
                )
                audit = switch_audit(traces, "A")
                safe = bool(
                    audit["switch_share"] >= MIN_SWITCH_SHARE
                    and audit["positive_switch_precision"] >= MIN_TRAIN_SWITCH_PRECISION
                    and audit["mean_joint_gain_per_context"] > 0.0
                    and audit["both_actions_deployed"]
                )
                candidates.append({
                    "positive_bonus": positive_bonus,
                    "harm_multiplier": harm_multiplier, "margin": margin,
                    "selected": selected, "traces": traces,
                    "audit": audit, "safe": safe,
                })
    safe = [value for value in candidates if value["safe"]]
    if safe:
        chosen = max(safe, key=lambda value: (
            value["audit"]["mean_joint_gain_per_context"],
            value["audit"]["positive_switch_precision"],
            -value["audit"]["worst_joint_switch_loss"],
            value["harm_multiplier"], value["margin"],
        ))
    else:
        chosen = next(value for value in candidates if value["margin"] >= 1e8)
    return chosen, [{
        "positive_bonus": value["positive_bonus"],
        "harm_multiplier": value["harm_multiplier"], "margin": value["margin"],
        **value["audit"], "safe": value["safe"],
    } for value in candidates]


def p_examples(game, a_selected, cache, projectors, fixed_p):
    alternative = next(action for action in P_ACTIONS if action != fixed_p)
    values = {kind: [] for kind in ("self", "joint", "positive", "harm")}
    for index, cells in sorted(game.items()):
        feature = pre_features(next(iter(cells.values())), cache, projectors)
        fixed_a = a_selected[f"{int(index)}|{fixed_p}"]
        other_a = a_selected[f"{int(index)}|{alternative}"]
        fixed = row_for(cells, fixed_p, fixed_a)
        other = row_for(cells, alternative, other_a)
        gain = {
            "self": float(other["payoffs"]["proposer_utility"])
            - float(fixed["payoffs"]["proposer_utility"]),
            "joint": float(other["payoffs"]["joint_utility"])
            - float(fixed["payoffs"]["joint_utility"]),
        }
        key = str(int(index))
        for kind in values:
            values[kind].append({
                "features": feature, "action": MODEL_ACTION,
                "target": target_value(gain, kind),
                "weight": 1.0 + 2.0 * min(1.0, abs(gain["joint"])),
                "group": int(index), "key": key,
            })
    return alternative, values


def full_p_predictions(game, cache, projectors, models):
    output = {}
    for index, cells in sorted(game.items()):
        feature = pre_features(next(iter(cells.values())), cache, projectors)
        output[str(int(index))] = {
            kind: model.predict(feature)[MODEL_ACTION] for kind, model in models.items()
        }
    return output


def deploy(
    game, a_predictions, p_predictions, fixed_cell, a_alternative, p_alternative,
    a_config, p_config,
):
    fixed_p, fixed_a = fixed_cell.split("|", 1)
    rows, traces = [], []
    for index, cells in sorted(game.items()):
        p_prediction = p_predictions[str(int(index))]
        p_score = risk_score(
            p_prediction, p_config["positive_bonus"], p_config["harm_multiplier"],
        )
        p_action = p_alternative if p_score > p_config["margin"] else fixed_p
        a_prediction = a_predictions[f"{int(index)}|{p_action}"]
        a_score = risk_score(
            a_prediction, a_config["positive_bonus"], a_config["harm_multiplier"],
        )
        a_action = a_alternative if a_score > a_config["margin"] else fixed_a
        chosen = row_for(cells, p_action, a_action)
        fixed = row_for(cells, fixed_p, fixed_a)
        rows.append(chosen)
        traces.append({
            "index": int(index), "p_action": p_action, "a_action": a_action,
            "p_switched": p_action != fixed_p, "a_switched": a_action != fixed_a,
            "p_risk_score": p_score, "a_risk_score": a_score,
            "realised_joint_gain": float(chosen["payoffs"]["joint_utility"])
            - float(fixed["payoffs"]["joint_utility"]),
        })
    return rows, traces


def game_audit(traces):
    switches = [value for value in traces if value["p_switched"] or value["a_switched"]]
    positive = sum(value["realised_joint_gain"] > 1e-12 for value in switches)
    harmful = sum(value["realised_joint_gain"] < -1e-12 for value in switches)
    losses = sorted(
        (-value["realised_joint_gain"] for value in switches if value["realised_joint_gain"] < 0),
        reverse=True,
    )
    cells = Counter(f"{value['p_action']}|{value['a_action']}" for value in traces)
    return {
        "claims": len(traces), "cell_counts": dict(cells),
        "p_switches": sum(value["p_switched"] for value in traces),
        "a_switches": sum(value["a_switched"] for value in traces),
        "switches": len(switches), "positive_switches": positive,
        "harmful_switches": harmful,
        "positive_switch_precision": positive / max(1, positive + harmful),
        "mean_realised_joint_gain": sum(value["realised_joint_gain"] for value in traces)
        / max(1, len(traces)),
        "worst_joint_switch_loss": losses[0] if losses else 0.0,
        "top5_joint_switch_loss": sum(losses[:5]),
        "both_players_dynamic": bool(
            0 < sum(value["p_switched"] for value in traces) < len(traces)
            and 0 < sum(value["a_switched"] for value in traces) < len(traces)
        ),
    }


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


def select_p_configuration(
    game, p_predictions, a_predictions, fixed_cell, a_alternative, p_alternative,
    a_config, fixed_metrics,
):
    candidates = []
    for positive_bonus in POSITIVE_BONUSES:
        for harm_multiplier in HARM_MULTIPLIERS:
            for margin in ROUTER_MARGINS:
                p_config = {
                    "positive_bonus": positive_bonus,
                    "harm_multiplier": harm_multiplier, "margin": margin,
                }
                rows, traces = deploy(
                    game, a_predictions, p_predictions, fixed_cell,
                    a_alternative, p_alternative, a_config, p_config,
                )
                metrics, routing = evaluate(rows), game_audit(traces)
                checks = task_checks(metrics, fixed_metrics)
                safe = bool(
                    all(checks.values()) and routing["both_players_dynamic"]
                    and routing["positive_switch_precision"] >= MIN_TRAIN_SWITCH_PRECISION
                    and routing["mean_realised_joint_gain"] > 0.0
                )
                candidates.append({
                    **p_config, "rows": rows, "traces": traces,
                    "metrics": metrics, "routing": routing,
                    "checks": checks, "safe": safe,
                })
    safe = [value for value in candidates if value["safe"]]
    if safe:
        selected = max(safe, key=lambda value: (
            value["metrics"]["mean_joint_utility"],
            value["routing"]["positive_switch_precision"],
            -value["routing"]["worst_joint_switch_loss"],
            value["harm_multiplier"], value["margin"],
        ))
    else:
        selected = next(value for value in candidates if value["margin"] >= 1e8)
    return selected, [{
        "positive_bonus": value["positive_bonus"],
        "harm_multiplier": value["harm_multiplier"], "margin": value["margin"],
        "metrics": value["metrics"], "routing": value["routing"],
        "checks": value["checks"], "safe": value["safe"],
    } for value in candidates]


def main():
    args = parse_args()
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    if not raw_train or not raw_valid:
        raise RuntimeError("Complete V11.7 train and validation games are required")

    # Stage 1: one statistically shared typed model, separate action margins.
    gate_mean, gate_risk = fit_gate_models(raw_train)
    train_gate_predictions = gate_oof_predictions(raw_train, gate_mean, gate_risk)
    gate_selected, gate_candidates = select_gate_configuration(raw_train, train_gate_predictions)
    gate_config = {
        "margins": gate_selected["margins"],
        "risk_multiplier": gate_selected["risk_multiplier"],
    }
    gated_train_rows = gate_selected["rows"]
    valid_gate_predictions = gate_full_predictions(raw_valid, gate_mean, gate_risk)
    gated_valid_rows = apply_gate_all(
        raw_valid, valid_gate_predictions, gate_config["margins"],
        gate_config["risk_multiplier"],
    )
    train_gate, valid_gate = gate_audit(gated_train_rows), gate_audit(gated_valid_rows)
    output_dir = Path(args.output_dir)
    write_rows(output_dir / "train_gated_game.jsonl", gated_train_rows)
    write_rows(output_dir / "valid_gated_game.jsonl", gated_valid_rows)
    train, valid = groups(gated_train_rows), groups(gated_valid_rows)

    # Stage 2: risk-sensitive A follower selected on grouped train OOF.
    cache = SemanticCache.load(args.embeddings)
    projectors = fit_projectors(all_rows(train), cache)
    artifact_dir = Path(args.artifact_dir)
    save_projectors(artifact_dir / "train_semantic_projectors.pkl", projectors)
    fixed_cell, fixed_means = best_fixed_cell(train)
    fixed_p, fixed_a = fixed_cell.split("|", 1)
    a_alternative, a_data = a_examples(train, cache, projectors, fixed_a)
    a_models, train_a_predictions = fit_bundle(a_data, A_FEATURE_NAMES)
    a_selected, a_candidates = select_a_configuration(
        train, train_a_predictions, fixed_a, a_alternative,
    )
    a_config = {
        "positive_bonus": a_selected["positive_bonus"],
        "harm_multiplier": a_selected["harm_multiplier"],
        "margin": a_selected["margin"],
    }
    train_a_actions = a_selected["selected"]
    valid_a_predictions = full_a_predictions(valid, cache, projectors, a_models, fixed_a)
    _, valid_a_traces = select_a_actions(
        valid, valid_a_predictions, fixed_a, a_alternative,
        a_config["positive_bonus"], a_config["harm_multiplier"], a_config["margin"],
    )
    valid_a_audit = switch_audit(valid_a_traces, "A")

    # Stage 3: P anticipates the frozen A rule and receives the same downside control.
    p_alternative, p_data = p_examples(
        train, train_a_actions, cache, projectors, fixed_p,
    )
    p_models, train_p_predictions = fit_bundle(p_data, P_FEATURE_NAMES)
    fixed_train_rows = [cells[fixed_cell] for _, cells in sorted(train.items())]
    fixed_valid_rows = [cells[fixed_cell] for _, cells in sorted(valid.items())]
    train_fixed, valid_fixed = evaluate(fixed_train_rows), evaluate(fixed_valid_rows)
    p_selected, p_candidates = select_p_configuration(
        train, train_p_predictions, train_a_predictions, fixed_cell,
        a_alternative, p_alternative, a_config, train_fixed,
    )
    p_config = {
        "positive_bonus": p_selected["positive_bonus"],
        "harm_multiplier": p_selected["harm_multiplier"],
        "margin": p_selected["margin"],
    }
    valid_p_predictions = full_p_predictions(valid, cache, projectors, p_models)
    valid_rows, valid_traces = deploy(
        valid, valid_a_predictions, valid_p_predictions, fixed_cell,
        a_alternative, p_alternative, a_config, p_config,
    )
    valid_dynamic = evaluate(valid_rows)
    valid_routing = game_audit(valid_traces)
    valid_checks = task_checks(valid_dynamic, valid_fixed)

    train_ready = bool(
        train_gate["train_effective_and_safe"] and a_selected["safe"]
        and p_selected["safe"]
    )
    validation_ready = bool(
        valid_gate["validation_effective_and_safe"]
        and all(valid_checks.values()) and valid_routing["both_players_dynamic"]
        and valid_routing["positive_switch_precision"] >= MIN_VALID_SWITCH_PRECISION
        and valid_routing["mean_realised_joint_gain"] > 0.0
        and valid_a_audit["positive_switch_precision"] >= MIN_VALID_SWITCH_PRECISION
        and valid_a_audit["mean_joint_gain_per_context"] > 0.0
    )
    ready = bool(train_ready and validation_ready)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "offline_only": True, "no_llm_recollection": True, "test_not_used": True,
        "selection_data": "grouped_train_oof_only",
        "game_form": "P leader anticipates typed risk-sensitive A follower",
        "reward_note": (
            "positive bonuses and harm multipliers influence train-only routing; "
            "readiness always uses original task metrics and realised joint utility"
        ),
        "gold_hidden_from_all_deployment_features": True,
        "gold_used_for_train_targets_and_offline_evaluation_only": True,
        "fixed_reference_cell": fixed_cell,
        "train_mean_joint_utility_by_fixed_cell": fixed_means,
        "typed_gate": {
            "configuration": gate_config,
            "partially_pooled_model_with_type_specific_margins": True,
            "mean_model": gate_mean.to_dict(), "risk_model": gate_risk.to_dict(),
            "train_candidates": gate_candidates,
            "train_oof": train_gate, "validation": valid_gate,
        },
        "a_router": {
            "fixed_action": fixed_a, "alternative_action": a_alternative,
            "configuration": a_config,
            "models": {key: value.to_dict() for key, value in a_models.items()},
            "train_candidates": a_candidates,
            "train_oof": a_selected["audit"], "validation": valid_a_audit,
        },
        "p_router": {
            "fixed_action": fixed_p, "alternative_action": p_alternative,
            "configuration": p_config,
            "models": {key: value.to_dict() for key, value in p_models.items()},
            "train_candidates": p_candidates,
        },
        "train_fixed": train_fixed,
        "train_oof_dynamic": p_selected["metrics"],
        "train_oof_dynamic_minus_fixed": metric_delta(p_selected["metrics"], train_fixed),
        "train_oof_checks": p_selected["checks"],
        "train_oof_routing": p_selected["routing"],
        "validation_fixed": valid_fixed,
        "validation_dynamic": valid_dynamic,
        "validation_dynamic_minus_fixed": metric_delta(valid_dynamic, valid_fixed),
        "validation_checks": valid_checks,
        "validation_routing": valid_routing,
        "train_ready": train_ready, "validation_ready": validation_ready,
        "ready_for_test_candidate": ready,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "typed_partial_pooling_gate_plus_asymmetric_risk_sequential_game",
        "fixed_reference_cell": fixed_cell,
        "typed_gate_configuration": gate_config,
        "a_router_configuration": a_config,
        "p_router_configuration": p_config,
        "gate_mean_model": gate_mean.to_dict(), "gate_risk_model": gate_risk.to_dict(),
        "a_models": {key: value.to_dict() for key, value in a_models.items()},
        "p_models": {key: value.to_dict() for key, value in p_models.items()},
        "ready_for_test": ready,
    }
    write_json(artifact_dir / "selection_summary.json", summary)
    write_json(artifact_dir / "policy.json", policy)
    write_json(artifact_dir / "validation_selected_records.json", valid_rows)
    write_json(artifact_dir / "validation_traces.json", valid_traces)
    print(json.dumps({
        "fixed_reference_cell": fixed_cell,
        "typed_gate_configuration": gate_config,
        "train_gate": train_gate, "validation_gate": valid_gate,
        "a_router_configuration": a_config,
        "train_a_routing": a_selected["audit"],
        "validation_a_routing": valid_a_audit,
        "p_router_configuration": p_config,
        "train_dynamic_minus_fixed": summary["train_oof_dynamic_minus_fixed"],
        "train_routing": p_selected["routing"],
        "validation_dynamic_minus_fixed": summary["validation_dynamic_minus_fixed"],
        "validation_routing": valid_routing,
        "train_ready": train_ready, "validation_ready": validation_ready,
        "ready_for_test_candidate": ready,
    }, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()
