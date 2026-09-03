"""Fit robust belief-aware sequential policies and apply the V6.1 safety gate."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

from .config import (
    ADVERSARY_ACTIONS,
    ARTIFACT_DIR,
    AUDIT_MIN_PREDICTED_GAIN,
    BELIEF_L2,
    BELIEF_LEARNING_RATE,
    BELIEF_STEPS,
    MAX_PROTOCOL_INVALID_RATE,
    MAX_VALID_ACCURACY_LOSS,
    MAX_VALID_EVIDENCE_F1_LOSS,
    MAX_VALID_FEVER_LOSS,
    MAX_VALID_MACRO_F1_LOSS,
    MIN_A_ACTIONS_USED,
    MIN_P_ACTIONS_USED,
    PROPOSER_ACTIONS,
    QRE_TEMPERATURE_A,
    QRE_TEMPERATURE_P,
    RIDGE_ALPHAS,
    ROLLOUT_DIR,
)
from .features import (
    BELIEF_FEATURE_NAMES,
    CLAIM_FEATURE_NAMES,
    POST_P_FEATURE_NAMES,
    claim_features,
    proposer_features,
)
from .learning import (
    ActionValueModel,
    BeliefModel,
    brier_score,
    choose_max,
    expected_calibration_error,
    fit_action_value_cv,
    softmax,
)
from .metrics import evaluate, evaluate_proposer
from .runtime import load_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def _clean_split(records, excluded_keys=()):
    excluded = set(excluded_keys)
    first_index = {}
    for row in sorted(records, key=lambda item: int(item["index"])):
        if row["claim_key"] not in excluded:
            first_index.setdefault(row["claim_key"], int(row["index"]))
    return [row for row in records if first_index.get(row["claim_key"]) == int(row["index"])]


def _groups(records):
    grouped = defaultdict(dict)
    for row in records:
        grouped[int(row["index"])][(row["p_action"], row["a_action"])] = row
    return grouped


def _unique_p(records):
    values = {}
    for row in records:
        values.setdefault((int(row["index"]), row["p_action"]), row)
    return list(values.values())


def _belief_features(row, belief_value=0.5):
    return proposer_features(
        row["statement"], row["numbered_ruling"], row["p_view"], row["a_view"],
        row["proposer"], belief_value,
    )


def _fit_belief(records):
    unique = _unique_p(records)
    oof_raw = {}
    for fold in range(5):
        train_rows = [row for row in unique if int(row["index"]) % 5 != fold]
        held = [row for row in unique if int(row["index"]) % 5 == fold]
        model = BeliefModel(BELIEF_FEATURE_NAMES).fit(
            [_belief_features(row) for row in train_rows],
            [row["proposer"]["label"] != row["true_label"] for row in train_rows],
            BELIEF_STEPS, BELIEF_LEARNING_RATE, BELIEF_L2,
        )
        for row in held:
            oof_raw[(int(row["index"]), row["p_action"])] = model.predict_raw(_belief_features(row))
    final = BeliefModel(BELIEF_FEATURE_NAMES).fit(
        [_belief_features(row) for row in unique],
        [row["proposer"]["label"] != row["true_label"] for row in unique],
        BELIEF_STEPS, BELIEF_LEARNING_RATE, BELIEF_L2,
    )
    keys = [(int(row["index"]), row["p_action"]) for row in unique]
    targets = [row["proposer"]["label"] != row["true_label"] for row in unique]
    final.fit_calibrator([oof_raw[key] for key in keys], targets)
    oof = {key: final.calibrate_probability(value) for key, value in oof_raw.items()}
    return final, oof


def _label_weights(records):
    first = {}
    for row in records:
        first.setdefault(int(row["index"]), int(row["true_label"]))
    counts = Counter(first.values())
    n = len(first)
    classes = max(1, len(counts))
    return {
        label: min(3.0, max(0.5, n / (classes * count)))
        for label, count in counts.items()
    }


def _opportunity_weights(records):
    unique = _unique_p(records)
    outcomes = [row["proposer"]["label"] != row["true_label"] for row in unique]
    counts = Counter(outcomes)
    return {
        value: min(3.0, max(0.5, len(outcomes) / (2 * max(1, count))))
        for value, count in counts.items()
    }


def _fit_a(records, oof_beliefs):
    opportunity_weight = _opportunity_weights(records)
    label_weight = _label_weights(records)
    grouped = _groups(records)
    examples = []
    for index, cells in grouped.items():
        for p_action in PROPOSER_ACTIONS:
            accept = cells[(p_action, "A-ACCEPT")]
            key = (index, p_action)
            p_wrong = accept["proposer"]["label"] != accept["true_label"]
            baseline = accept["payoffs"]["adversary_utility"]
            for a_action in ADVERSARY_ACTIONS:
                row = cells[(p_action, a_action)]
                examples.append({
                    "features": _belief_features(row, oof_beliefs[key]),
                    "action": a_action,
                    "target": 0.0 if a_action == "A-ACCEPT" else row["payoffs"]["adversary_utility"] - baseline,
                    "weight": opportunity_weight[p_wrong] * label_weight[int(row["true_label"])],
                    # Keep all P/A cells for one claim in the same CV fold;
                    # otherwise another P strategy for the held claim leaks.
                    "group": index,
                })
    return fit_action_value_cv(
        examples, ADVERSARY_ACTIONS, POST_P_FEATURE_NAMES, RIDGE_ALPHAS
    )


def _a_values(a_model, features):
    values = a_model.predict(features)
    values["A-ACCEPT"] = 0.0
    return values


def _choose_a(values):
    audit_actions = [action for action in ADVERSARY_ACTIONS if action != "A-ACCEPT"]
    best_audit = max(sorted(audit_actions), key=lambda action: values[action])
    return best_audit if values[best_audit] > AUDIT_MIN_PREDICTED_GAIN else "A-ACCEPT"


def _fit_p(records, a_model, oof_beliefs):
    grouped = _groups(records)
    label_weight = _label_weights(records)
    examples = []
    for index, cells in grouped.items():
        sample = next(iter(cells.values()))
        initial = claim_features(sample["statement"], sample["numbered_ruling"], sample["p_view"])
        for p_action in PROPOSER_ACTIONS:
            rows = {a: cells[(p_action, a)] for a in ADVERSARY_ACTIONS}
            representative = rows[ADVERSARY_ACTIONS[0]]
            belief = oof_beliefs[(index, p_action)]
            predicted_a = _a_values(a_model, _belief_features(representative, belief))
            deployed_a = _choose_a(predicted_a)
            target = rows[deployed_a]["payoffs"]["proposer_utility"]
            examples.append({
                "features": initial,
                "action": p_action,
                "target": target,
                "weight": label_weight[int(sample["true_label"])],
                "group": index,
            })
    return fit_action_value_cv(
        examples, PROPOSER_ACTIONS, CLAIM_FEATURE_NAMES, RIDGE_ALPHAS
    )


def _select(records, belief_model, p_model, a_model):
    grouped = _groups(records)
    selected, traces = [], []
    for index, cells in sorted(grouped.items()):
        sample = next(iter(cells.values()))
        initial = claim_features(sample["statement"], sample["numbered_ruling"], sample["p_view"])
        p_values = p_model.predict(initial)
        p_probabilities = softmax(p_values, QRE_TEMPERATURE_P)
        p_action = choose_max(p_values)
        p_row = cells[(p_action, ADVERSARY_ACTIONS[0])]
        belief = belief_model.predict(_belief_features(p_row))
        a_features = _belief_features(p_row, belief)
        a_values = _a_values(a_model, a_features)
        a_probabilities = softmax(a_values, QRE_TEMPERATURE_A)
        a_action = _choose_a(a_values)
        row = dict(cells[(p_action, a_action)])
        row["policy_trace"] = {
            "p_values": p_values,
            "p_probabilities": p_probabilities,
            "p_error_belief": belief,
            "a_values": a_values,
            "a_probabilities": a_probabilities,
        }
        selected.append(row)
        traces.append(row["policy_trace"])
    return selected, traces


def _fixed_pair(train, valid):
    means = {}
    for p in PROPOSER_ACTIONS:
        for a in ADVERSARY_ACTIONS:
            subset = [row for row in train if row["p_action"] == p and row["a_action"] == a]
            means[(p, a)] = sum((row["payoffs"]["proposer_utility"] + row["payoffs"]["adversary_utility"]) / 2 for row in subset) / len(subset)
    pair = max(sorted(means), key=lambda value: means[value])
    selected = [row for row in valid if (row["p_action"], row["a_action"]) == pair]
    return pair, means[pair], selected


def _entropy(probabilities):
    return -sum(value * math.log(max(value, 1e-12)) for value in probabilities.values())


def _deviation_gains(valid, selected, belief_model, a_model):
    grouped = _groups(valid)
    a_gains, p_gains = [], []
    for deployed in selected:
        index = int(deployed["index"])
        cells = grouped[index]
        p = deployed["p_action"]
        a = deployed["a_action"]
        a_gains.append(max(cells[(p, candidate)]["payoffs"]["adversary_utility"] for candidate in ADVERSARY_ACTIONS) - cells[(p, a)]["payoffs"]["adversary_utility"])
        p_values = {}
        for candidate_p in PROPOSER_ACTIONS:
            representative = cells[(candidate_p, ADVERSARY_ACTIONS[0])]
            belief = belief_model.predict(_belief_features(representative))
            candidate_a = _choose_a(_a_values(a_model, _belief_features(representative, belief)))
            p_values[candidate_p] = cells[(candidate_p, candidate_a)]["payoffs"]["proposer_utility"]
        p_gains.append(max(p_values.values()) - p_values[p])
    return {
        "mean_a_unilateral_deviation_gain": sum(a_gains) / len(a_gains),
        "max_a_unilateral_deviation_gain": max(a_gains),
        "mean_p_unilateral_deviation_gain": sum(p_gains) / len(p_gains),
        "max_p_unilateral_deviation_gain": max(p_gains),
    }


def _validation_gate_checks(dynamic_metrics, fixed_metrics, dynamic_p_only):
    return {
        "joint_utility_beats_fixed": dynamic_metrics["mean_joint_utility"] > fixed_metrics["mean_joint_utility"],
        "accuracy_not_worse_than_fixed": dynamic_metrics["accuracy"] >= fixed_metrics["accuracy"] - MAX_VALID_ACCURACY_LOSS,
        "macro_f1_not_worse_than_fixed": dynamic_metrics["macro_f1"] >= fixed_metrics["macro_f1"] - MAX_VALID_MACRO_F1_LOSS,
        "evidence_f1_not_worse_than_fixed": dynamic_metrics["evidence_f1"] >= fixed_metrics["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
        "fever_not_worse_than_fixed": dynamic_metrics["fever_joint"] >= fixed_metrics["fever_joint"] - MAX_VALID_FEVER_LOSS,
        "accuracy_not_worse_than_dynamic_p_only": dynamic_metrics["accuracy"] >= dynamic_p_only["accuracy"] - MAX_VALID_ACCURACY_LOSS,
        "macro_f1_not_worse_than_dynamic_p_only": dynamic_metrics["macro_f1"] >= dynamic_p_only["macro_f1"] - MAX_VALID_MACRO_F1_LOSS,
        "evidence_f1_not_worse_than_dynamic_p_only": dynamic_metrics["evidence_f1"] >= dynamic_p_only["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
        "fever_not_worse_than_dynamic_p_only": dynamic_metrics["fever_joint"] >= dynamic_p_only["fever_joint"] - MAX_VALID_FEVER_LOSS,
        "protocol_is_reliable": dynamic_metrics["behaviour"]["protocol_invalid_rate"] <= MAX_PROTOCOL_INVALID_RATE,
        "p_policy_is_not_collapsed": len(dynamic_metrics["p_action_counts"]) >= MIN_P_ACTIONS_USED,
        "a_policy_is_not_collapsed": len(dynamic_metrics["a_action_counts"]) >= MIN_A_ACTIONS_USED,
    }


def main():
    args = parse_args()
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    valid = _clean_split(raw_valid)
    valid_keys = {row["claim_key"] for row in valid}
    train = _clean_split(raw_train, excluded_keys=valid_keys)
    if not train or not valid:
        raise RuntimeError("Clean train and validation games are required")
    belief_model, oof_beliefs = _fit_belief(train)
    a_model = _fit_a(train, oof_beliefs)
    p_model = _fit_p(train, a_model, oof_beliefs)
    dynamic, traces = _select(valid, belief_model, p_model, a_model)
    pair, train_pair_utility, fixed = _fixed_pair(train, valid)
    dynamic_metrics, fixed_metrics = evaluate(dynamic), evaluate(fixed)
    dynamic_p_only = evaluate_proposer(dynamic)
    unique_valid_p = _unique_p(valid)
    belief_probabilities = [belief_model.predict(_belief_features(row)) for row in unique_valid_p]
    belief_targets = [row["proposer"]["label"] != row["true_label"] for row in unique_valid_p]
    belief_metrics = {
        "n": len(unique_valid_p),
        "brier": brier_score(belief_probabilities, belief_targets),
        "ece": expected_calibration_error(belief_probabilities, belief_targets),
        "mean_predicted_error": sum(belief_probabilities) / len(belief_probabilities),
        "observed_error": sum(belief_targets) / len(belief_targets),
    }
    deviation = _deviation_gains(valid, dynamic, belief_model, a_model)
    gate_checks = _validation_gate_checks(dynamic_metrics, fixed_metrics, dynamic_p_only)
    ready = all(gate_checks.values())
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    policy = {
        "schema_version": "6.1",
        "policy_type": "belief_aware_sequential_best_response",
        "equilibrium_role": "Policy distributions and best responses directly select test actions; no post-hoc Nash table is used.",
        "belief_model": belief_model.to_dict(),
        "proposer_q_model": p_model.to_dict(),
        "adversary_q_model": a_model.to_dict(),
        "qre_temperature_p": QRE_TEMPERATURE_P,
        "qre_temperature_a": QRE_TEMPERATURE_A,
        "deployment": "P uses argmax Q; A audits only when its predicted utility gain over ACCEPT exceeds the frozen margin",
        "audit_min_predicted_gain": AUDIT_MIN_PREDICTED_GAIN,
        "ready_for_test": ready,
        "validation_gate": {
            "checks": gate_checks,
            "metric_loss_tolerances": {
                "accuracy": MAX_VALID_ACCURACY_LOSS,
                "macro_f1": MAX_VALID_MACRO_F1_LOSS,
                "evidence_f1": MAX_VALID_EVIDENCE_F1_LOSS,
                "fever_joint": MAX_VALID_FEVER_LOSS,
            },
        },
        "train_claim_keys": sorted({row["claim_key"] for row in train}),
        "valid_claim_keys": sorted(valid_keys),
    }
    write_json(artifact_dir / "policy.json", policy)
    write_json(artifact_dir / "validation_selected_records.json", dynamic)
    write_json(artifact_dir / "selection_summary.json", {
        "schema_version": "6.1",
        "cleaning": {
            "raw_train_claims": len({row["index"] for row in raw_train}),
            "clean_train_claims": len({row["index"] for row in train}),
            "raw_valid_claims": len({row["index"] for row in raw_valid}),
            "clean_valid_claims": len({row["index"] for row in valid}),
            "cross_split_claim_keys_removed_from_train": len({row["claim_key"] for row in raw_train} & valid_keys),
        },
        "dynamic_validation": dynamic_metrics,
        "dynamic_p_only_validation": dynamic_p_only,
        "train_selected_fixed_pair": {"p_action": pair[0], "a_action": pair[1], "train_mean_joint_utility": train_pair_utility, "validation": fixed_metrics},
        "dynamic_minus_fixed": {key: dynamic_metrics[key] - fixed_metrics[key] for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint", "mean_joint_utility")},
        "belief_calibration": belief_metrics,
        "router_cv": {
            "p": getattr(p_model, "cv_diagnostics", {}),
            "a_relative_to_accept": getattr(a_model, "cv_diagnostics", {}),
        },
        "equilibrium_diagnostics": {
            **deviation,
            "mean_p_strategy_entropy": sum(_entropy(trace["p_probabilities"]) for trace in traces) / len(traces),
            "mean_a_strategy_entropy": sum(_entropy(trace["a_probabilities"]) for trace in traces) / len(traces),
            "p_actions_used": len(dynamic_metrics["p_action_counts"]),
            "a_actions_used": len(dynamic_metrics["a_action_counts"]),
        },
        "validation_gate_checks": gate_checks,
        "ready_for_test": ready,
    })
    print(f"Dynamic validation: {dynamic_metrics}")
    print(f"Fixed pair {pair}: {fixed_metrics}")
    print(f"Dynamic P-only: {dynamic_p_only}")
    print(f"Belief: {belief_metrics}")
    print(f"Deviation: {deviation}")
    print(f"Gate checks: {gate_checks}")
    print(f"READY_FOR_TEST={ready}")


if __name__ == "__main__":
    main()
