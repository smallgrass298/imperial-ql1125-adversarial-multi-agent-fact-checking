"""Fit V7 factorised Bayesian sequential policies and validation gates."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v6_1.learning import (
    ActionValueModel,
    BeliefModel,
    brier_score,
    choose_max,
    expected_calibration_error,
    fit_action_value_cv,
    softmax,
)
from game_theory_experiments_v5_full.metrics import macro_f1

from .config import (
    ADVERSARY_ACTIONS,
    ARTIFACT_DIR,
    AUDIT_MIN_PREDICTED_GAIN,
    AUDIT_MIN_PROTOCOL_VALIDITY,
    BELIEF_L2,
    BELIEF_LEARNING_RATE,
    BELIEF_STEPS,
    MAX_MEAN_A_DEVIATION_GAIN,
    MAX_MEAN_P_DEVIATION_GAIN,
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
    REPO_ROOT,
)
from .features import (
    BELIEF_FEATURE_NAMES,
    CLAIM_FEATURE_NAMES,
    POST_P_FEATURE_NAMES,
    claim_features,
    proposer_features,
)
from .collect_game import claim_key
from .metrics import evaluate, evaluate_proposer
from .runtime import load_jsonl, write_json


BAYESIAN_TABLE_BLEND = 0.40


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument(
        "--a3-records",
        default=str(REPO_ROOT / "game_theory_experiments_v2" / "results" / "v7baseline_valid_records_A3.json"),
    )
    return parser.parse_args()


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
        grouped[int(row["index"])][(row["p_action"], row["a_action"])] = row
    return grouped


def _unique_p(records):
    values = {}
    for row in records:
        values.setdefault((int(row["index"]), row["p_action"]), row)
    return list(values.values())


def _evidence_incomplete(row):
    chosen = set(row["proposer"].get("evidence", []))
    return not any(set(gold) <= chosen for gold in row["gold_evidence_sets"])


def _base_features(row):
    return proposer_features(
        row["statement"], row["numbered_ruling"], row["p_view"], row["a_view"],
        row["proposer"], 0.5, 0.5,
    )


def _post_features(row, label_belief, evidence_belief):
    return proposer_features(
        row["statement"], row["numbered_ruling"], row["p_view"], row["a_view"],
        row["proposer"], label_belief, evidence_belief,
    )


def _fit_one_belief(records, target_fn):
    unique = _unique_p(records)
    oof_raw = {}
    folds = min(5, len({int(row["index"]) for row in unique}))
    for fold in range(folds):
        train = [row for row in unique if int(row["index"]) % folds != fold]
        held = [row for row in unique if int(row["index"]) % folds == fold]
        model = BeliefModel(BELIEF_FEATURE_NAMES).fit(
            [_base_features(row) for row in train],
            [target_fn(row) for row in train],
            BELIEF_STEPS, BELIEF_LEARNING_RATE, BELIEF_L2,
        )
        for row in held:
            oof_raw[(int(row["index"]), row["p_action"])] = model.predict_raw(_base_features(row))
    final = BeliefModel(BELIEF_FEATURE_NAMES).fit(
        [_base_features(row) for row in unique],
        [target_fn(row) for row in unique],
        BELIEF_STEPS, BELIEF_LEARNING_RATE, BELIEF_L2,
    )
    keys = [(int(row["index"]), row["p_action"]) for row in unique]
    targets = [target_fn(row) for row in unique]
    final.fit_calibrator([oof_raw[key] for key in keys], targets)
    oof = {key: final.calibrate_probability(value) for key, value in oof_raw.items()}
    return final, oof


def _label_weights(records):
    labels = {}
    for row in records:
        labels.setdefault(int(row["index"]), int(row["true_label"]))
    counts = Counter(labels.values())
    n = len(labels)
    return {label: min(3.0, max(0.5, n / (3 * count))) for label, count in counts.items()}


def _posterior_types(label_error, evidence_error):
    l = min(1.0, max(0.0, float(label_error)))
    e = min(1.0, max(0.0, float(evidence_error)))
    return {
        "LABEL_OK|EVIDENCE_OK": (1.0 - l) * (1.0 - e),
        "LABEL_OK|EVIDENCE_BAD": (1.0 - l) * e,
        "LABEL_BAD|EVIDENCE_OK": l * (1.0 - e),
        "LABEL_BAD|EVIDENCE_BAD": l * e,
    }


def _true_type(row):
    label = "LABEL_BAD" if row["proposer"].get("label") != row["true_label"] else "LABEL_OK"
    evidence = "EVIDENCE_BAD" if _evidence_incomplete(row) else "EVIDENCE_OK"
    return f"{label}|{evidence}"


def _build_type_payoff_table(records):
    grouped = _groups(records)
    totals = defaultdict(lambda: {"a_delta": 0.0, "p_utility": 0.0, "a_utility": 0.0, "n": 0})
    for index, cells in grouped.items():
        for p_action in PROPOSER_ACTIONS:
            accept = cells[(p_action, "A-ACCEPT")]
            state = _true_type(accept)
            baseline_a = accept["payoffs"]["adversary_utility"]
            for a_action in ADVERSARY_ACTIONS:
                row = cells[(p_action, a_action)]
                bucket = totals[(state, p_action, a_action)]
                bucket["a_delta"] += row["payoffs"]["adversary_utility"] - baseline_a
                bucket["p_utility"] += row["payoffs"]["proposer_utility"]
                bucket["a_utility"] += row["payoffs"]["adversary_utility"]
                bucket["n"] += 1
    table = {}
    for (state, p_action, a_action), bucket in totals.items():
        table.setdefault(state, {}).setdefault(p_action, {})[a_action] = {
            key: (value / bucket["n"] if key != "n" else int(value))
            for key, value in bucket.items()
        }
    return table


def _table_expected_delta(table, posterior, p_action, a_action):
    numerator = 0.0
    covered = 0.0
    for state, probability in posterior.items():
        cell = table.get(state, {}).get(p_action, {}).get(a_action)
        if cell:
            numerator += probability * float(cell["a_delta"])
            covered += probability
    return numerator / covered if covered > 1e-12 else 0.0


def _a_examples(records, label_oof, evidence_oof):
    grouped = _groups(records)
    label_weight = _label_weights(records)
    contribution, validity = [], []
    for index, cells in grouped.items():
        for p_action in PROPOSER_ACTIONS:
            accept = cells[(p_action, "A-ACCEPT")]
            key = (index, p_action)
            features = _post_features(accept, label_oof[key], evidence_oof[key])
            baseline = accept["payoffs"]["adversary_utility"]
            weight = label_weight[int(accept["true_label"])]
            for a_action in ADVERSARY_ACTIONS:
                row = cells[(p_action, a_action)]
                contribution.append({
                    "features": features,
                    "action": a_action,
                    "target": 0.0 if a_action == "A-ACCEPT" else row["payoffs"]["adversary_utility"] - baseline,
                    "weight": weight,
                    "group": index,
                })
                validity.append({
                    "features": features,
                    "action": a_action,
                    "target": 1.0 if a_action == "A-ACCEPT" else float(row["adversary"].get("protocol_valid", False)),
                    "weight": 1.0,
                    "group": index,
                })
    return contribution, validity


def _fit_a(records, label_oof, evidence_oof):
    contribution, validity = _a_examples(records, label_oof, evidence_oof)
    contribution_model = fit_action_value_cv(
        contribution, ADVERSARY_ACTIONS, POST_P_FEATURE_NAMES, RIDGE_ALPHAS
    )
    validity_model = fit_action_value_cv(
        validity, ADVERSARY_ACTIONS, POST_P_FEATURE_NAMES, RIDGE_ALPHAS
    )
    return contribution_model, validity_model


def _a_response(contribution_model, validity_model, features, table, posterior, p_action):
    contextual = contribution_model.predict(features)
    validity = {key: min(1.0, max(0.0, value)) for key, value in validity_model.predict(features).items()}
    values = {"A-ACCEPT": 0.0}
    for action in ADVERSARY_ACTIONS:
        if action == "A-ACCEPT":
            continue
        table_value = _table_expected_delta(table, posterior, p_action, action)
        values[action] = (1.0 - BAYESIAN_TABLE_BLEND) * contextual[action] + BAYESIAN_TABLE_BLEND * table_value
    eligible = [
        action for action in ADVERSARY_ACTIONS if action != "A-ACCEPT"
        and values[action] > AUDIT_MIN_PREDICTED_GAIN
        and validity[action] >= AUDIT_MIN_PROTOCOL_VALIDITY
    ]
    if not eligible:
        probabilities = {action: float(action == "A-ACCEPT") for action in ADVERSARY_ACTIONS}
        selected = "A-ACCEPT"
    else:
        scores = {"A-ACCEPT": 0.0, **{action: values[action] for action in eligible}}
        partial = softmax(scores, QRE_TEMPERATURE_A)
        probabilities = {action: partial.get(action, 0.0) for action in ADVERSARY_ACTIONS}
        selected = max(sorted(scores), key=lambda action: scores[action])
    return {
        "values": values,
        "contextual_values": contextual,
        "validity": validity,
        "probabilities": probabilities,
        "selected": selected,
        "posterior_types": posterior,
    }


def _fit_p(records, label_oof, evidence_oof, a_model, validity_model, table):
    grouped = _groups(records)
    label_weight = _label_weights(records)
    contribution_examples, validity_examples = _a_examples(records, label_oof, evidence_oof)
    folds = min(5, len(grouped))
    # The A response used to create each P training target is fitted without
    # that claim. This prevents P's apparent advantage from being created by
    # an A model that already saw the same claim/action outcomes.
    cross_fitted = {}
    for fold in range(folds):
        contribution_train = [
            example for example in contribution_examples
            if int(example["group"]) % folds != fold
        ]
        validity_train = [
            example for example in validity_examples
            if int(example["group"]) % folds != fold
        ]
        fold_a = ActionValueModel(
            ADVERSARY_ACTIONS, POST_P_FEATURE_NAMES, a_model.alpha
        ).fit(contribution_train)
        fold_validity = ActionValueModel(
            ADVERSARY_ACTIONS, POST_P_FEATURE_NAMES, validity_model.alpha
        ).fit(validity_train)
        fold_records = [row for row in records if int(row["index"]) % folds != fold]
        cross_fitted[fold] = (fold_a, fold_validity, _build_type_payoff_table(fold_records))
    examples = []
    for index, cells in grouped.items():
        response_a, response_validity, response_table = cross_fitted[index % folds]
        sample = next(iter(cells.values()))
        initial = claim_features(sample["statement"], sample["numbered_ruling"], sample["p_view"])
        for p_action in PROPOSER_ACTIONS:
            representative = cells[(p_action, "A-ACCEPT")]
            label_belief = label_oof[(index, p_action)]
            evidence_belief = evidence_oof[(index, p_action)]
            features = _post_features(representative, label_belief, evidence_belief)
            response = _a_response(
                response_a, response_validity, features, response_table,
                _posterior_types(label_belief, evidence_belief), p_action,
            )
            target = sum(
                probability * cells[(p_action, action)]["payoffs"]["proposer_utility"]
                for action, probability in response["probabilities"].items()
            )
            examples.append({
                "features": initial,
                "action": p_action,
                "target": target,
                "weight": label_weight[int(sample["true_label"])],
                "group": index,
            })
    return fit_action_value_cv(examples, PROPOSER_ACTIONS, CLAIM_FEATURE_NAMES, RIDGE_ALPHAS)


def _select(records, label_model, evidence_model, p_model, a_model, validity_model, table):
    grouped = _groups(records)
    selected, traces = [], []
    for index, cells in sorted(grouped.items()):
        sample = next(iter(cells.values()))
        initial = claim_features(sample["statement"], sample["numbered_ruling"], sample["p_view"])
        p_values = p_model.predict(initial)
        p_action = choose_max(p_values)
        representative = cells[(p_action, "A-ACCEPT")]
        label_belief = label_model.predict(_base_features(representative))
        evidence_belief = evidence_model.predict(_base_features(representative))
        features = _post_features(representative, label_belief, evidence_belief)
        a_response = _a_response(
            a_model, validity_model, features, table,
            _posterior_types(label_belief, evidence_belief), p_action,
        )
        a_action = a_response["selected"]
        row = dict(cells[(p_action, a_action)])
        trace = {
            "p_values": p_values,
            "p_probabilities": softmax(p_values, QRE_TEMPERATURE_P),
            "p_label_error_belief": label_belief,
            "p_evidence_error_belief": evidence_belief,
            "a_response": a_response,
        }
        row["policy_trace"] = trace
        selected.append(row)
        traces.append(trace)
    return selected, traces


def _fixed_pair(train, valid):
    means = {}
    for p_action in PROPOSER_ACTIONS:
        for a_action in ADVERSARY_ACTIONS:
            subset = [row for row in train if row["p_action"] == p_action and row["a_action"] == a_action]
            means[(p_action, a_action)] = sum(
                (row["payoffs"]["proposer_utility"] + row["payoffs"]["adversary_utility"]) / 2
                for row in subset
            ) / len(subset)
    pair = max(sorted(means), key=lambda key: means[key])
    return pair, means[pair], [row for row in valid if (row["p_action"], row["a_action"]) == pair]


def _deviation_gains(valid, selected, label_model, evidence_model, a_model, validity_model, table):
    grouped = _groups(valid)
    p_gains, a_gains = [], []
    for deployed in selected:
        cells = grouped[int(deployed["index"])]
        p_action, a_action = deployed["p_action"], deployed["a_action"]
        current = cells[(p_action, a_action)]
        a_gains.append(
            max(cells[(p_action, action)]["payoffs"]["adversary_utility"] for action in ADVERSARY_ACTIONS)
            - current["payoffs"]["adversary_utility"]
        )
        candidate_values = {}
        for candidate_p in PROPOSER_ACTIONS:
            representative = cells[(candidate_p, "A-ACCEPT")]
            lb = label_model.predict(_base_features(representative))
            eb = evidence_model.predict(_base_features(representative))
            response = _a_response(
                a_model, validity_model, _post_features(representative, lb, eb), table,
                _posterior_types(lb, eb), candidate_p,
            )
            candidate_a = response["selected"]
            candidate_values[candidate_p] = cells[(candidate_p, candidate_a)]["payoffs"]["proposer_utility"]
        p_gains.append(max(candidate_values.values()) - candidate_values[p_action])
    return {
        "mean_p_unilateral_deviation_gain": sum(p_gains) / len(p_gains),
        "max_p_unilateral_deviation_gain": max(p_gains),
        "mean_a_unilateral_deviation_gain": sum(a_gains) / len(a_gains),
        "max_a_unilateral_deviation_gain": max(a_gains),
    }


def _belief_metrics(records, model, target_fn):
    unique = _unique_p(records)
    predictions = [model.predict(_base_features(row)) for row in unique]
    targets = [target_fn(row) for row in unique]
    return {
        "n": len(unique),
        "brier": brier_score(predictions, targets),
        "ece": expected_calibration_error(predictions, targets),
        "mean_predicted": sum(predictions) / len(predictions),
        "observed": sum(targets) / len(targets),
    }


def _entropy(probabilities):
    return -sum(value * math.log(max(value, 1e-12)) for value in probabilities.values())


def _matched_a3_metrics(path, valid_records):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    by_key = {}
    for row in raw:
        by_key.setdefault(claim_key(row["statement"]), row)
    claim_rows = {}
    for row in valid_records:
        claim_rows.setdefault(row["claim_key"], row)
    missing = sorted(set(claim_rows) - set(by_key))
    if missing:
        raise RuntimeError(f"Matched A3 is missing {len(missing)} clean validation claims")
    selected = [by_key[key] for key in sorted(claim_rows)]
    gold = [int(row["true_label"]) for row in selected]
    predicted = [int(row["pred_label"]) for row in selected]
    def mean(name):
        values = [float(row[name]) for row in selected]
        values = [value for value in values if not math.isnan(value)]
        return sum(values) / len(values) if values else 0.0
    return {
        "n": len(selected),
        "accuracy": sum(g == p for g, p in zip(gold, predicted)) / len(selected),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": mean("ev_prec"),
        "evidence_recall": mean("ev_rec"),
        "evidence_f1": mean("ev_f1"),
        "fever_joint": sum(bool(row["fever_ok"]) for row in selected) / len(selected),
        "source_records": str(path),
        "clean_claim_matching": True,
    }


def _gate(dynamic, fixed, p_only, deviation, a3=None):
    checks = {
        "joint_utility_beats_fixed": dynamic["mean_joint_utility"] > fixed["mean_joint_utility"],
        "protocol_is_reliable": dynamic["behaviour"]["protocol_invalid_rate"] <= MAX_PROTOCOL_INVALID_RATE,
        "p_policy_is_dynamic": len(dynamic["p_action_counts"]) >= MIN_P_ACTIONS_USED,
        "a_policy_is_dynamic": len(dynamic["a_action_counts"]) >= MIN_A_ACTIONS_USED,
        "mean_p_deviation_is_bounded": deviation["mean_p_unilateral_deviation_gain"] <= MAX_MEAN_P_DEVIATION_GAIN,
        "mean_a_deviation_is_bounded": deviation["mean_a_unilateral_deviation_gain"] <= MAX_MEAN_A_DEVIATION_GAIN,
        "a_actual_contribution_is_nonnegative": dynamic["behaviour"]["mean_label_delta"] >= 0.0 and dynamic["behaviour"]["mean_evidence_f1_delta"] >= -1e-9,
        "accuracy_not_worse_than_fixed": dynamic["accuracy"] >= fixed["accuracy"] - MAX_VALID_ACCURACY_LOSS,
        "macro_f1_not_worse_than_fixed": dynamic["macro_f1"] >= fixed["macro_f1"] - MAX_VALID_MACRO_F1_LOSS,
        "evidence_f1_not_worse_than_fixed": dynamic["evidence_f1"] >= fixed["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
        "fever_not_worse_than_fixed": dynamic["fever_joint"] >= fixed["fever_joint"] - MAX_VALID_FEVER_LOSS,
        "accuracy_not_worse_than_p_only": dynamic["accuracy"] >= p_only["accuracy"] - MAX_VALID_ACCURACY_LOSS,
        "macro_f1_not_worse_than_p_only": dynamic["macro_f1"] >= p_only["macro_f1"] - MAX_VALID_MACRO_F1_LOSS,
        "evidence_f1_not_worse_than_p_only": dynamic["evidence_f1"] >= p_only["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
        "fever_not_worse_than_p_only": dynamic["fever_joint"] >= p_only["fever_joint"] - MAX_VALID_FEVER_LOSS,
    }
    if a3 is not None:
        checks.update({
            "accuracy_not_worse_than_matched_a3": dynamic["accuracy"] >= a3["accuracy"] - MAX_VALID_ACCURACY_LOSS,
            "macro_f1_not_worse_than_matched_a3": dynamic["macro_f1"] >= a3["macro_f1"] - MAX_VALID_MACRO_F1_LOSS,
            "evidence_f1_not_worse_than_matched_a3": dynamic["evidence_f1"] >= a3["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
            "fever_not_worse_than_matched_a3": dynamic["fever_joint"] >= a3["fever_joint"] - MAX_VALID_FEVER_LOSS,
        })
    return checks


def main():
    args = parse_args()
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    valid = _clean_split(raw_valid)
    valid_keys = {row["claim_key"] for row in valid}
    train = _clean_split(raw_train, valid_keys)
    if not train or not valid:
        raise RuntimeError("Complete clean train and validation games are required")
    a3_path = Path(args.a3_records)
    if not a3_path.exists():
        raise RuntimeError(f"Matched A3 validation records are required: {a3_path}")
    a3_metrics = _matched_a3_metrics(a3_path, valid)
    label_model, label_oof = _fit_one_belief(
        train, lambda row: row["proposer"].get("label") != row["true_label"]
    )
    evidence_model, evidence_oof = _fit_one_belief(train, _evidence_incomplete)
    a_model, validity_model = _fit_a(train, label_oof, evidence_oof)
    type_table = _build_type_payoff_table(train)
    p_model = _fit_p(
        train, label_oof, evidence_oof, a_model, validity_model, type_table
    )
    selected, traces = _select(
        valid, label_model, evidence_model, p_model, a_model, validity_model, type_table
    )
    pair, pair_utility, fixed_rows = _fixed_pair(train, valid)
    dynamic_metrics = evaluate(selected)
    p_only_metrics = evaluate_proposer(selected)
    fixed_metrics = evaluate(fixed_rows)
    deviation = _deviation_gains(
        valid, selected, label_model, evidence_model, a_model, validity_model, type_table
    )
    gate = _gate(dynamic_metrics, fixed_metrics, p_only_metrics, deviation, a3_metrics)
    ready = all(gate.values())
    label_belief_metrics = _belief_metrics(
        valid, label_model, lambda row: row["proposer"].get("label") != row["true_label"]
    )
    evidence_belief_metrics = _belief_metrics(valid, evidence_model, _evidence_incomplete)
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    policy = {
        "schema_version": "7.0",
        "policy_type": "factorised_bayesian_stackelberg_qre",
        "game_timing": "Nature hidden type -> P action -> P report -> A posterior and response -> factorised arbitration",
        "equilibrium_definition": "Approximate Bayesian sequential equilibrium: A uses posterior expected QRE response; P Q-values are fitted to utility after anticipating that response; unilateral deviation gains are gated.",
        "label_error_belief_model": label_model.to_dict(),
        "evidence_error_belief_model": evidence_model.to_dict(),
        "proposer_q_model": p_model.to_dict(),
        "adversary_contribution_model": a_model.to_dict(),
        "adversary_protocol_model": validity_model.to_dict(),
        "type_payoff_table": type_table,
        "bayesian_table_blend": BAYESIAN_TABLE_BLEND,
        "qre_temperature_p": QRE_TEMPERATURE_P,
        "qre_temperature_a": QRE_TEMPERATURE_A,
        "audit_min_predicted_gain": AUDIT_MIN_PREDICTED_GAIN,
        "audit_min_protocol_validity": AUDIT_MIN_PROTOCOL_VALIDITY,
        "ready_for_test": ready,
        "validation_gate": gate,
        "train_claim_keys": sorted({row["claim_key"] for row in train}),
        "valid_claim_keys": sorted(valid_keys),
    }
    summary = {
        "schema_version": "7.0",
        "cleaning": {
            "raw_train_claims": len({row["index"] for row in raw_train}),
            "clean_train_claims": len({row["index"] for row in train}),
            "raw_valid_claims": len({row["index"] for row in raw_valid}),
            "clean_valid_claims": len({row["index"] for row in valid}),
        },
        "dynamic_validation": dynamic_metrics,
        "same_selected_p_only": p_only_metrics,
        "train_selected_fixed_pair": {
            "p_action": pair[0], "a_action": pair[1],
            "train_mean_joint_utility": pair_utility, "validation": fixed_metrics,
        },
        "matched_a3_validation": a3_metrics,
        "dynamic_minus_fixed": {
            key: dynamic_metrics[key] - fixed_metrics[key]
            for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint", "mean_joint_utility")
        },
        "dynamic_minus_p_only": {
            key: dynamic_metrics[key] - p_only_metrics[key]
            for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
        },
        "dynamic_minus_matched_a3": {
            key: dynamic_metrics[key] - a3_metrics[key]
            for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
        },
        "belief_calibration": {
            "label_error": label_belief_metrics,
            "evidence_incomplete": evidence_belief_metrics,
        },
        "router_cv": {
            "p_after_anticipated_a": getattr(p_model, "cv_diagnostics", {}),
            "p_targets_use_cross_fitted_a_response": True,
            "a_actual_contribution": getattr(a_model, "cv_diagnostics", {}),
            "a_protocol_validity": getattr(validity_model, "cv_diagnostics", {}),
        },
        "bayesian_equilibrium": {
            "hidden_types": list(_posterior_types(0.5, 0.5)),
            "type_payoff_table": type_table,
            "diagnostics": {
                **deviation,
                "mean_p_strategy_entropy": sum(_entropy(trace["p_probabilities"]) for trace in traces) / len(traces),
                "mean_a_strategy_entropy": sum(_entropy(trace["a_response"]["probabilities"]) for trace in traces) / len(traces),
            },
        },
        "validation_gate_checks": gate,
        "ready_for_test": ready,
    }
    write_json(artifact_dir / "policy.json", policy)
    write_json(artifact_dir / "validation_selected_records.json", selected)
    write_json(artifact_dir / "selection_summary.json", summary)
    print(f"Dynamic validation: {dynamic_metrics}")
    print(f"Same-P P-only: {p_only_metrics}")
    print(f"Fixed pair {pair}: {fixed_metrics}")
    print(f"Bayesian equilibrium deviation: {deviation}")
    print(f"Gate checks: {gate}")
    print(f"READY_FOR_TEST={ready}")


if __name__ == "__main__":
    main()
