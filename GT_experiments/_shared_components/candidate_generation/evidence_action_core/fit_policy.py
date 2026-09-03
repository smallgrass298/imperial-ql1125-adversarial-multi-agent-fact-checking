"""Fit V8 Bayesian audit routing using clean-train OOF selection, then validate once."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from game_theory_experiments_v5_full.metrics import macro_f1
from game_theory_experiments_v6_1.learning import ActionValueModel, BeliefModel, fit_action_value_cv, softmax
from game_theory_experiments_v7.collect_game import claim_key

from .config import (
    A_ACTIONS, ARTIFACT_DIR, AUDIT_ACTIONS, BELIEF_L2, BELIEF_LEARNING_RATE,
    BELIEF_STEPS, GAIN_THRESHOLDS, MAX_OOF_HARMFUL_RATE, MAX_OOF_INVALID_RATE,
    MAX_VALID_ACCURACY_LOSS, MAX_VALID_EVIDENCE_F1_LOSS, MAX_VALID_FEVER_LOSS,
    MAX_VALID_MACRO_F1_LOSS, MIN_OOF_AUDITS, QRE_TEMPERATURE, REPO_ROOT,
    RIDGE_ALPHAS, ROLLOUT_DIR, VALIDITY_THRESHOLDS,
)
from .features import BELIEF_FEATURE_NAMES, FEATURE_NAMES, audit_features
from .metrics import evaluate, evaluate_proposer
from .runtime import load_jsonl, write_json


BAYESIAN_TABLE_BLEND = 0.25


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--a3-records", default=str(REPO_ROOT / "game_theory_experiments_v2" / "results" / "v7baseline_valid_records_A3.json"))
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
        grouped[int(row["index"])][row["a_action"]] = row
    for index, cells in grouped.items():
        missing = set(A_ACTIONS) - set(cells)
        if missing:
            raise RuntimeError(f"Claim {index} missing actions: {sorted(missing)}")
    return grouped


def _accept_rows(records):
    return [row for row in records if row["a_action"] == "A-ACCEPT"]


def _missing(row):
    chosen = set(row["proposer"].get("evidence", []))
    return not any(set(gold) <= chosen for gold in row["gold_evidence_sets"])


def _noisy(row):
    chosen = set(row["proposer"].get("evidence", []))
    gold_union = {index for values in row["gold_evidence_sets"] for index in values}
    return bool(chosen - gold_union)


def _base(row):
    return audit_features(row, 0.5, 0.5, 0.5)


def _fit_belief(records, target_fn):
    rows = _accept_rows(records)
    folds = min(5, len(rows))
    raw_oof = {}
    for fold in range(folds):
        train = [row for row in rows if int(row["index"]) % folds != fold]
        held = [row for row in rows if int(row["index"]) % folds == fold]
        model = BeliefModel(BELIEF_FEATURE_NAMES).fit(
            [_base(row) for row in train], [target_fn(row) for row in train],
            BELIEF_STEPS, BELIEF_LEARNING_RATE, BELIEF_L2,
        )
        for row in held:
            raw_oof[int(row["index"])] = model.predict_raw(_base(row))
    final = BeliefModel(BELIEF_FEATURE_NAMES).fit(
        [_base(row) for row in rows], [target_fn(row) for row in rows],
        BELIEF_STEPS, BELIEF_LEARNING_RATE, BELIEF_L2,
    )
    targets = [target_fn(row) for row in rows]
    final.fit_calibrator([raw_oof[int(row["index"])] for row in rows], targets)
    return final, {index: final.calibrate_probability(value) for index, value in raw_oof.items()}


def _type_name(row):
    return "|".join([
        "LABEL_BAD" if row["proposer"].get("label") != row["true_label"] else "LABEL_OK",
        "MISSING" if _missing(row) else "COMPLETE",
        "NOISY" if _noisy(row) else "CLEAN",
    ])


def posterior_types(label, missing, noisy):
    result = {}
    for label_bad in (False, True):
        for is_missing in (False, True):
            for is_noisy in (False, True):
                probability = (label if label_bad else 1-label) * (missing if is_missing else 1-missing) * (noisy if is_noisy else 1-noisy)
                name = "|".join([
                    "LABEL_BAD" if label_bad else "LABEL_OK",
                    "MISSING" if is_missing else "COMPLETE",
                    "NOISY" if is_noisy else "CLEAN",
                ])
                result[name] = probability
    return result


def _type_table(records):
    totals = defaultdict(list)
    for row in records:
        totals[(_type_name(row), row["a_action"])].append(float(row["payoffs"]["a_local"]))
    table = {}
    for (state, action), values in totals.items():
        table.setdefault(state, {})[action] = {"mean_a_local": sum(values)/len(values), "n": len(values)}
    return table


def _table_value(table, posterior, action):
    numerator = covered = 0.0
    for state, probability in posterior.items():
        cell = table.get(state, {}).get(action)
        if cell:
            numerator += probability * float(cell["mean_a_local"])
            covered += probability
    return numerator / covered if covered else 0.0


def _features(row, beliefs):
    return audit_features(row, beliefs[0], beliefs[1], beliefs[2])


def _examples(records, oof):
    grouped = _groups(records)
    contribution, validity = [], []
    for index, cells in grouped.items():
        features = _features(cells["A-ACCEPT"], (oof[0][index], oof[1][index], oof[2][index]))
        for action, row in cells.items():
            contribution.append({"features": features, "action": action, "target": float(row["payoffs"]["a_local"]), "group": index})
            validity.append({"features": features, "action": action, "target": 1.0 if action == "A-ACCEPT" else float(row["adversary"].get("protocol_valid", False)), "group": index})
    return contribution, validity


def predict_actions(value_model, validity_model, features, table, posterior):
    contextual = value_model.predict(features)
    validity = {action: min(1.0, max(0.0, value)) for action, value in validity_model.predict(features).items()}
    values = {"A-ACCEPT": 0.0}
    for action in AUDIT_ACTIONS:
        values[action] = (1-BAYESIAN_TABLE_BLEND)*contextual[action] + BAYESIAN_TABLE_BLEND*_table_value(table, posterior, action)
    return values, validity


def choose_action(values, validity, gain_threshold, validity_threshold, enabled=True):
    if not enabled:
        return "A-ACCEPT"
    eligible = [action for action in AUDIT_ACTIONS if values[action] >= gain_threshold and validity[action] >= validity_threshold]
    return max(sorted(eligible), key=lambda action: values[action]) if eligible else "A-ACCEPT"


def _oof_predictions(records, oof, final_value, final_validity):
    grouped = _groups(records)
    contribution, validity_examples = _examples(records, oof)
    folds = min(5, len(grouped))
    predictions = {}
    for fold in range(folds):
        train_c = [example for example in contribution if int(example["group"]) % folds != fold]
        train_v = [example for example in validity_examples if int(example["group"]) % folds != fold]
        value_model = ActionValueModel(A_ACTIONS, FEATURE_NAMES, final_value.alpha).fit(train_c)
        validity_model = ActionValueModel(A_ACTIONS, FEATURE_NAMES, final_validity.alpha).fit(train_v)
        table = _type_table([row for row in records if int(row["index"]) % folds != fold])
        for index, cells in grouped.items():
            if index % folds != fold:
                continue
            beliefs = (oof[0][index], oof[1][index], oof[2][index])
            predictions[index] = predict_actions(value_model, validity_model, _features(cells["A-ACCEPT"], beliefs), table, posterior_types(*beliefs))
    return predictions


def _select_threshold(records, predictions):
    grouped = _groups(records)
    baseline = evaluate([cells["A-ACCEPT"] for cells in grouped.values()])
    candidates = []
    for gain in GAIN_THRESHOLDS:
        for valid in VALIDITY_THRESHOLDS:
            selected = []
            for index, cells in sorted(grouped.items()):
                values, validity = predictions[index]
                selected.append(cells[choose_action(values, validity, gain, valid)])
            metrics = evaluate(selected)
            audits = [row for row in selected if row["a_action"] != "A-ACCEPT"]
            harmful = sum(row["outcome"]["events"]["harmful"] for row in audits) / len(audits) if audits else 1.0
            invalid = sum(row["outcome"]["events"]["protocol_invalid"] for row in audits) / len(audits) if audits else 1.0
            safe = (
                len(audits) >= MIN_OOF_AUDITS and harmful <= MAX_OOF_HARMFUL_RATE and invalid <= MAX_OOF_INVALID_RATE
                and len(metrics["a_action_counts"]) >= 2
                and metrics["accuracy"] >= baseline["accuracy"] - 0.005
                and metrics["macro_f1"] >= baseline["macro_f1"] - 0.005
                and metrics["evidence_f1"] >= baseline["evidence_f1"] - 1e-9
                and metrics["fever_joint"] >= baseline["fever_joint"] - 0.005
                and metrics["behaviour"]["mean_a_local"] > 0.0
            )
            score = (metrics["evidence_f1"], metrics["fever_joint"], metrics["macro_f1"], metrics["accuracy"], metrics["behaviour"]["mean_a_local"])
            candidates.append({"gain_threshold": gain, "validity_threshold": valid, "safe": safe, "audits": len(audits), "harmful_rate": harmful, "invalid_rate": invalid, "metrics": metrics, "score": score})
    safe = [candidate for candidate in candidates if candidate["safe"]]
    selected = max(safe, key=lambda value: value["score"]) if safe else None
    return selected, candidates, baseline


def _select_valid(records, beliefs_models, value_model, validity_model, table, threshold, enabled):
    grouped = _groups(records)
    selected, traces = [], []
    for index, cells in sorted(grouped.items()):
        accept = cells["A-ACCEPT"]
        raw = _base(accept)
        beliefs = tuple(model.predict(raw) for model in beliefs_models)
        values, validity = predict_actions(value_model, validity_model, _features(accept, beliefs), table, posterior_types(*beliefs))
        action = choose_action(values, validity, threshold[0], threshold[1], enabled)
        row = dict(cells[action])
        row["policy_trace"] = {"beliefs": {"label_error": beliefs[0], "missing_evidence": beliefs[1], "noisy_evidence": beliefs[2]}, "values": values, "validity": validity, "qre": softmax(values, QRE_TEMPERATURE)}
        selected.append(row)
        traces.append(row["policy_trace"])
    return selected, traces


def _matched_a3(path, valid_records):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    by_key = {claim_key(row["statement"]): row for row in raw}
    keys = sorted({row["claim_key"] for row in valid_records})
    missing = set(keys) - set(by_key)
    if missing:
        raise RuntimeError(f"Matched A3 missing {len(missing)} claims")
    selected = [by_key[key] for key in keys]
    gold, pred = [int(row["true_label"]) for row in selected], [int(row["pred_label"]) for row in selected]
    def mean(name):
        values = [float(row[name]) for row in selected if not math.isnan(float(row[name]))]
        return sum(values)/len(values) if values else 0.0
    return {"n": len(selected), "accuracy": sum(a==b for a,b in zip(gold,pred))/len(selected), "macro_f1": macro_f1(gold,pred), "evidence_precision": mean("ev_prec"), "evidence_recall": mean("ev_rec"), "evidence_f1": mean("ev_f1"), "fever_joint": sum(bool(row["fever_ok"]) for row in selected)/len(selected)}


def main():
    args = parse_args()
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    valid = _clean_split(raw_valid)
    valid_keys = {row["claim_key"] for row in valid}
    train = _clean_split(raw_train, valid_keys)
    if not train or not valid:
        raise RuntimeError("Complete clean train/valid games are required")
    label_model, label_oof = _fit_belief(train, lambda row: row["proposer"].get("label") != row["true_label"])
    missing_model, missing_oof = _fit_belief(train, _missing)
    noisy_model, noisy_oof = _fit_belief(train, _noisy)
    oof = (label_oof, missing_oof, noisy_oof)
    contribution, validity_examples = _examples(train, oof)
    value_model = fit_action_value_cv(contribution, A_ACTIONS, FEATURE_NAMES, RIDGE_ALPHAS)
    validity_model = fit_action_value_cv(validity_examples, A_ACTIONS, FEATURE_NAMES, RIDGE_ALPHAS)
    table = _type_table(train)
    oof_predictions = _oof_predictions(train, oof, value_model, validity_model)
    chosen, candidates, train_p_only = _select_threshold(train, oof_predictions)
    enabled = chosen is not None
    threshold = (chosen["gain_threshold"], chosen["validity_threshold"]) if enabled else (0.05, 0.85)
    selected, traces = _select_valid(valid, (label_model, missing_model, noisy_model), value_model, validity_model, table, threshold, enabled)
    valid_grouped = _groups(valid)
    p_only_rows = [cells["A-ACCEPT"] for cells in valid_grouped.values()]
    train_grouped = _groups(train)
    fixed_means = {action: sum(cells[action]["payoffs"]["adversary_utility"] for cells in train_grouped.values())/len(train_grouped) for action in A_ACTIONS}
    fixed_action = max(sorted(fixed_means), key=lambda action: fixed_means[action])
    fixed_rows = [cells[fixed_action] for cells in valid_grouped.values()]
    dynamic, p_only, fixed = evaluate(selected), evaluate(p_only_rows), evaluate(fixed_rows)
    a3 = _matched_a3(args.a3_records, valid)
    deviation = sum(max(cells[action]["payoffs"]["adversary_utility"] for action in A_ACTIONS) - cells[row["a_action"]]["payoffs"]["adversary_utility"] for row, cells in zip(selected, (valid_grouped[int(row["index"])] for row in selected))) / len(selected)
    gates = {
        "clean_train_oof_policy_is_safe": enabled,
        "validation_uses_at_least_two_A_actions": len(dynamic["a_action_counts"]) >= 2,
        "accuracy_not_worse_than_fixed": dynamic["accuracy"] >= fixed["accuracy"] - MAX_VALID_ACCURACY_LOSS,
        "macro_f1_not_worse_than_fixed": dynamic["macro_f1"] >= fixed["macro_f1"] - MAX_VALID_MACRO_F1_LOSS,
        "evidence_f1_not_worse_than_fixed": dynamic["evidence_f1"] >= fixed["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
        "fever_not_worse_than_fixed": dynamic["fever_joint"] >= fixed["fever_joint"] - MAX_VALID_FEVER_LOSS,
        "evidence_f1_improves_over_same_P": dynamic["evidence_f1"] > p_only["evidence_f1"],
        "mean_actual_A_contribution_positive": dynamic["behaviour"]["mean_a_local"] > 0.0,
        "mean_A_deviation_gain_bounded": deviation <= 0.20,
        "accuracy_not_worse_than_A3": dynamic["accuracy"] >= a3["accuracy"] - MAX_VALID_ACCURACY_LOSS,
        "macro_f1_not_worse_than_A3": dynamic["macro_f1"] >= a3["macro_f1"] - MAX_VALID_MACRO_F1_LOSS,
        "evidence_f1_not_worse_than_A3": dynamic["evidence_f1"] >= a3["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
        "fever_not_worse_than_A3": dynamic["fever_joint"] >= a3["fever_joint"] - MAX_VALID_FEVER_LOSS,
    }
    ready = all(gates.values())
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    policy = {
        "schema_version": "8.0", "policy_type": "focused_bayesian_audit_game",
        "scope": "P-FALSIFY is frozen; A dynamically selects ACCEPT, LABEL, COMPLETE, or PRUNE",
        "equilibrium_scope": "Bayesian best-response audit subgame; not claimed as a full two-player Nash equilibrium",
        "belief_models": {"label_error": label_model.to_dict(), "missing_evidence": missing_model.to_dict(), "noisy_evidence": noisy_model.to_dict()},
        "a_value_model": value_model.to_dict(), "a_validity_model": validity_model.to_dict(),
        "type_payoff_table": table, "bayesian_table_blend": BAYESIAN_TABLE_BLEND,
        "gain_threshold": threshold[0], "validity_threshold": threshold[1], "a_enabled": enabled,
        "ready_for_test": ready, "validation_gates": gates,
        "train_claim_keys": sorted({row["claim_key"] for row in train}), "valid_claim_keys": sorted(valid_keys),
    }
    summary = {
        "schema_version": "8.0", "clean_train_claims": len(train_grouped), "clean_valid_claims": len(valid_grouped),
        "oof_selected": chosen, "oof_candidates": candidates, "oof_p_only": train_p_only,
        "dynamic_validation": dynamic, "same_P_only_validation": p_only,
        "train_selected_fixed_action": {"action": fixed_action, "train_mean_A_utility": fixed_means[fixed_action], "validation": fixed},
        "matched_A3_validation": a3,
        "dynamic_minus_A3": {key: dynamic[key]-a3[key] for key in ("accuracy","macro_f1","evidence_precision","evidence_recall","evidence_f1","fever_joint")},
        "bayesian_diagnostics": {"hidden_types": list(posterior_types(.5,.5,.5)), "mean_A_unilateral_deviation_gain": deviation, "mean_strategy_entropy": sum(-sum(p*math.log(max(p,1e-12)) for p in trace["qre"].values()) for trace in traces)/len(traces)},
        "validation_gates": gates, "ready_for_test": ready,
    }
    write_json(artifact_dir / "policy.json", policy)
    write_json(artifact_dir / "validation_selected_records.json", selected)
    write_json(artifact_dir / "selection_summary.json", summary)
    print(f"Dynamic: {dynamic}")
    print(f"Same P only: {p_only}")
    print(f"Fixed {fixed_action}: {fixed}")
    print(f"Matched A3: {a3}")
    print(f"READY_FOR_TEST={ready}")


if __name__ == "__main__":
    main()

