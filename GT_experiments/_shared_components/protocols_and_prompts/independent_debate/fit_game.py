"""Fit contextual payoff matrices and solve a QRE strategy pair per claim."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv, softmax
from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling
from game_theory_experiments_v7.features import CLAIM_FEATURE_NAMES, claim_features
from game_theory_experiments_v4.runtime import load_jsonl, write_json

from . import SCHEMA_VERSION
from .config import (
    A_ACTIONS,
    ALPHAS,
    ARTIFACT_DIR,
    CELL_ACTIONS,
    FOLDS,
    MAX_ACCURACY_LOSS,
    MAX_EVIDENCE_F1_LOSS,
    MAX_FEVER_LOSS,
    MAX_MACRO_F1_LOSS,
    MAX_MEAN_REGRET,
    MIN_ACTION_SHARE,
    P_ACTIONS,
    QRE_STEPS,
    QRE_TEMPERATURE,
    ROLLOUT_DIR,
)
from .metrics import evaluate


SCOUT_FEATURE_NAMES = (
    "scout_parsed", "scout_component_count", "scout_multi_hop",
    "scout_boundary_high", "scout_contradiction_high",
    "scout_temporal_numeric_high", "scout_p_decompose_prior",
    "scout_p_chain_prior", "scout_a_falsify_prior",
    "scout_a_boundary_prior", "scout_reason_tokens",
)
FEATURE_NAMES = CLAIM_FEATURE_NAMES + SCOUT_FEATURE_NAMES
TASK_KEYS = (
    "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
    "evidence_f1", "fever_joint", "mean_joint_utility",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def action_key(p_action, a_action):
    return f"{p_action}|{a_action}"


def groups(records):
    output = defaultdict(dict)
    for row in records:
        output[int(row["index"])][action_key(row["p_action"], row["a_action"])] = row
    expected = set(CELL_ACTIONS)
    for index, cells in output.items():
        if set(cells) != expected:
            raise RuntimeError(f"Claim {index} has cells {sorted(cells)}, expected {sorted(expected)}")
    return dict(output)


def context_features(row):
    sentence_rows = parse_numbered_ruling(row["numbered_ruling"])
    view = {
        "indices": [index for index, _ in sentence_rows],
        "pool_size": len(sentence_rows), "mean_relevance": 0.0,
    }
    values = claim_features(row["statement"], row["numbered_ruling"], view)
    scout = row["scout"]
    values.update({
        "scout_parsed": float(bool(scout.get("parsed_ok"))),
        "scout_component_count": min(1.0, float(scout.get("component_count", 1)) / 6.0),
        "scout_multi_hop": float(scout.get("hop_type") == "MULTI"),
        "scout_boundary_high": float(scout.get("boundary_risk") == "HIGH"),
        "scout_contradiction_high": float(scout.get("contradiction_risk") == "HIGH"),
        "scout_temporal_numeric_high": float(scout.get("temporal_numeric_risk") == "HIGH"),
        "scout_p_decompose_prior": float(scout.get("p_strategy_prior") == "P-DECOMPOSE"),
        "scout_p_chain_prior": float(scout.get("p_strategy_prior") == "P-CHAIN"),
        "scout_a_falsify_prior": float(scout.get("a_strategy_prior") == "A-FALSIFY"),
        "scout_a_boundary_prior": float(scout.get("a_strategy_prior") == "A-BOUNDARY"),
        "scout_reason_tokens": min(1.0, len(str(scout.get("reason", "")).split()) / 40.0),
    })
    return values


def examples(game, target):
    output = []
    for index, cells in game.items():
        features = context_features(next(iter(cells.values())))
        for action, row in cells.items():
            output.append({
                "features": features, "action": action,
                "target": float(row["payoffs"][target]),
                "weight": 1.0, "group": int(index),
            })
    return output


def fit_models(game):
    values = {}
    for name, target in (
        ("p", "proposer_utility"),
        ("a", "adversary_utility"),
        ("joint", "joint_utility"),
    ):
        values[name] = fit_action_value_cv(
            examples(game, target), CELL_ACTIONS, FEATURE_NAMES, ALPHAS, folds=FOLDS,
        )
    return values


def oof_predictions(game, fitted, folds=FOLDS):
    group_ids = sorted(game)
    folds = min(folds, len(group_ids))
    output = {}
    all_examples = {
        name: examples(game, target)
        for name, target in (
            ("p", "proposer_utility"),
            ("a", "adversary_utility"),
            ("joint", "joint_utility"),
        )
    }
    for fold in range(folds):
        fold_models = {
            name: ActionValueModel(CELL_ACTIONS, FEATURE_NAMES, fitted[name].alpha).fit([
                row for row in rows if int(row["group"]) % folds != fold
            ])
            for name, rows in all_examples.items()
        }
        for index in group_ids:
            if index % folds != fold:
                continue
            features = context_features(next(iter(game[index].values())))
            predicted = {name: model.predict(features) for name, model in fold_models.items()}
            output[index] = {
                action: {name: predicted[name][action] for name in predicted}
                for action in CELL_ACTIONS
            }
    return output


def model_predictions(game, models):
    output = {}
    for index, cells in game.items():
        features = context_features(next(iter(cells.values())))
        predicted = {name: model.predict(features) for name, model in models.items()}
        output[index] = {
            action: {name: predicted[name][action] for name in predicted}
            for action in CELL_ACTIONS
        }
    return output


def entropy(probabilities):
    return -sum(value * math.log(max(value, 1e-12)) for value in probabilities.values())


def qre(matrix):
    p_prob = {action: 1.0 / len(P_ACTIONS) for action in P_ACTIONS}
    a_prob = {action: 1.0 / len(A_ACTIONS) for action in A_ACTIONS}
    p_values = a_values = None
    for _ in range(QRE_STEPS):
        p_values = {
            p: sum(a_prob[a] * matrix[action_key(p, a)]["p"] for a in A_ACTIONS)
            for p in P_ACTIONS
        }
        a_values = {
            a: sum(p_prob[p] * matrix[action_key(p, a)]["a"] for p in P_ACTIONS)
            for a in A_ACTIONS
        }
        next_p = softmax(p_values, QRE_TEMPERATURE)
        next_a = softmax(a_values, QRE_TEMPERATURE)
        p_prob = {key: 0.5 * p_prob[key] + 0.5 * next_p[key] for key in P_ACTIONS}
        a_prob = {key: 0.5 * a_prob[key] + 0.5 * next_a[key] for key in A_ACTIONS}
    p_action = max(sorted(P_ACTIONS), key=lambda key: p_prob[key])
    a_action = max(sorted(A_ACTIONS), key=lambda key: a_prob[key])
    expected_p = sum(
        p_prob[p] * a_prob[a] * matrix[action_key(p, a)]["p"]
        for p in P_ACTIONS for a in A_ACTIONS
    )
    expected_a = sum(
        p_prob[p] * a_prob[a] * matrix[action_key(p, a)]["a"]
        for p in P_ACTIONS for a in A_ACTIONS
    )
    p_best = max(
        sum(a_prob[a] * matrix[action_key(p, a)]["p"] for a in A_ACTIONS)
        for p in P_ACTIONS
    )
    a_best = max(
        sum(p_prob[p] * matrix[action_key(p, a)]["a"] for p in P_ACTIONS)
        for a in A_ACTIONS
    )
    return {
        "p_action": p_action, "a_action": a_action,
        "p_probabilities": p_prob, "a_probabilities": a_prob,
        "p_expected_values": p_values, "a_expected_values": a_values,
        "p_regret": p_best - expected_p, "a_regret": a_best - expected_a,
        "p_entropy": entropy(p_prob), "a_entropy": entropy(a_prob),
    }


def select(game, predictions):
    rows, traces = [], []
    for index, cells in sorted(game.items()):
        trace = qre(predictions[index])
        rows.append(cells[action_key(trace["p_action"], trace["a_action"])])
        traces.append({"index": index, **trace, "predicted_matrix": predictions[index]})
    return rows, traces


def fixed_pair(train, valid):
    means = {
        action: sum(cells[action]["payoffs"]["joint_utility"] for cells in train.values()) / len(train)
        for action in CELL_ACTIONS
    }
    action = max(sorted(CELL_ACTIONS), key=lambda key: means[key])
    return action, means, [cells[action] for cells in valid.values()]


def deltas(left, right):
    return {key: left[key] - right[key] for key in TASK_KEYS}


def dynamic_actions(metrics):
    return (
        len(metrics["p_action_counts"]) == 2
        and len(metrics["a_action_counts"]) == 2
        and all(value / metrics["n"] >= MIN_ACTION_SHARE for value in metrics["p_action_counts"].values())
        and all(value / metrics["n"] >= MIN_ACTION_SHARE for value in metrics["a_action_counts"].values())
    )


def safety(dynamic, fixed, traces):
    mean_p_regret = sum(trace["p_regret"] for trace in traces) / len(traces)
    mean_a_regret = sum(trace["a_regret"] for trace in traces) / len(traces)
    return {
        "joint_utility_beats_fixed": dynamic["mean_joint_utility"] > fixed["mean_joint_utility"] + 1e-12,
        "accuracy_safe": dynamic["accuracy"] >= fixed["accuracy"] - MAX_ACCURACY_LOSS,
        "macro_f1_safe": dynamic["macro_f1"] >= fixed["macro_f1"] - MAX_MACRO_F1_LOSS,
        "evidence_f1_safe": dynamic["evidence_f1"] >= fixed["evidence_f1"] - MAX_EVIDENCE_F1_LOSS,
        "fever_safe": dynamic["fever_joint"] >= fixed["fever_joint"] - MAX_FEVER_LOSS,
        "both_players_are_dynamic": dynamic_actions(dynamic),
        "mean_p_regret_bounded": mean_p_regret <= MAX_MEAN_REGRET,
        "mean_a_regret_bounded": mean_a_regret <= MAX_MEAN_REGRET,
    }


def empirical_matrix(game):
    output = {}
    for action in CELL_ACTIONS:
        rows = [cells[action] for cells in game.values()]
        output[action] = {
            name: sum(row["payoffs"][key] for row in rows) / len(rows)
            for name, key in (
                ("p", "proposer_utility"),
                ("a", "adversary_utility"),
                ("joint", "joint_utility"),
            )
        }
    return output


def main():
    args = parse_args()
    train, valid = groups(load_jsonl(args.train)), groups(load_jsonl(args.valid))
    if not train or not valid:
        raise RuntimeError("Complete V11 train and validation games are required")
    models = fit_models(train)
    oof_predictions_by_claim = oof_predictions(train, models)
    oof_rows, oof_traces = select(train, oof_predictions_by_claim)
    valid_predictions = model_predictions(valid, models)
    valid_rows, valid_traces = select(valid, valid_predictions)
    fixed_action, fixed_means, train_fixed_rows = fixed_pair(train, train)
    valid_fixed_rows = [cells[fixed_action] for cells in valid.values()]
    train_dynamic, train_fixed = evaluate(oof_rows), evaluate(train_fixed_rows)
    valid_dynamic, valid_fixed = evaluate(valid_rows), evaluate(valid_fixed_rows)
    train_checks = safety(train_dynamic, train_fixed, oof_traces)
    valid_checks = safety(valid_dynamic, valid_fixed, valid_traces)
    ready = all(train_checks.values()) and all(valid_checks.values())
    summary = {
        "schema_version": SCHEMA_VERSION,
        "game_definition": "Scout belief -> simultaneous independent P/A strategies -> conditional P rebuttal on disagreement -> blind comparative Judge",
        "test_not_run": True,
        "gold_hidden_from_scout_agents_rebuttal_and_judge": True,
        "gold_used_for_train_payoff_targets_and_offline_metrics_only": True,
        "complete_payoff_matrix": True,
        "clean_train_claims": len(train), "clean_validation_claims": len(valid),
        "empirical_train_payoff_matrix": empirical_matrix(train),
        "average_empirical_qre": qre(empirical_matrix(train)),
        "models": {key: model.to_dict() for key, model in models.items()},
        "router_cv": {key: model.cv_diagnostics for key, model in models.items()},
        "train_selected_fixed_pair": {
            "cell": fixed_action, "train_mean_joint_utility_by_cell": fixed_means,
            "train_oof_metrics": train_fixed,
        },
        "train_oof_dynamic": train_dynamic,
        "train_oof_dynamic_minus_fixed": deltas(train_dynamic, train_fixed),
        "train_oof_checks": train_checks,
        "validation_fixed": valid_fixed,
        "validation_dynamic": valid_dynamic,
        "validation_dynamic_minus_fixed": deltas(valid_dynamic, valid_fixed),
        "validation_checks": valid_checks,
        "validation_mean_regret": {
            "p": sum(trace["p_regret"] for trace in valid_traces) / len(valid_traces),
            "a": sum(trace["a_regret"] for trace in valid_traces) / len(valid_traces),
        },
        "ready_for_test_candidate": ready,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "contextual_independent_debate_qre",
        "p_actions": list(P_ACTIONS), "a_actions": list(A_ACTIONS),
        "qre_temperature": QRE_TEMPERATURE, "qre_steps": QRE_STEPS,
        "models": {key: model.to_dict() for key, model in models.items()},
        "fixed_reference_cell": fixed_action,
        "validation_checks": valid_checks, "ready_for_test": ready,
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_selected_records.json", valid_rows)
    write_json(artifact / "validation_traces.json", valid_traces)
    print(json.dumps(summary, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()
