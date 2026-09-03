"""Partially pooled typed correction Gate with predicted downside control."""

from __future__ import annotations

from collections import Counter

from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v11_6_3_selective_follower.gate import (
    FEATURE_NAMES as BASE_FEATURE_NAMES,
    features as base_features,
)
from game_theory_experiments_v11_7_typed_adversary.payoffs import materialise_v117

from .config import (
    ALPHAS,
    FOLDS,
    GATE_MARGINS,
    GATE_RISK_MULTIPLIERS,
    MIN_GATE_TRAIN_ACCEPTED,
    MIN_GATE_TRAIN_PRECISION,
    MIN_GATE_VALID_PRECISION,
    MIN_GATE_VALID_USEFUL,
)


MODEL_ACTION = "VALUE"
TYPED_FEATURE_NAMES = (
    "typed_falsify", "typed_boundary",
    "typed_retry", "typed_protocol_valid",
    "target_tokens", "ledger_tokens",
    "ledger_supported", "ledger_contradicted", "ledger_not_established",
    "error_contradiction", "error_attribution", "error_date_quantity",
    "error_boundary", "error_missing_component",
)
FEATURE_NAMES = BASE_FEATURE_NAMES + TYPED_FEATURE_NAMES


def is_disagreement(row):
    a = row.get("adversary") or {}
    return bool(
        a.get("typed_certificate_valid")
        and row["proposer"].get("label") in {0, 1, 2}
        and a.get("label") in {0, 1, 2}
        and row["proposer"].get("label") != a.get("label")
    )


def features(row):
    values = base_features(row)
    a = row["adversary"]
    ledger = str(a.get("component_ledger", "")).upper()
    target = str(a.get("audit_target", a.get("target_component", "")))
    error = str(a.get("error_type", "NONE")).upper()
    values.update({
        "typed_falsify": float(row["a_action"] == "A-FALSIFY"),
        "typed_boundary": float(row["a_action"] == "A-BOUNDARY"),
        "typed_retry": float(bool(a.get("retry_called"))),
        "typed_protocol_valid": float(bool(a.get("typed_certificate_valid"))),
        "target_tokens": min(1.0, len(target.split()) / 40.0),
        "ledger_tokens": min(1.0, len(ledger.split()) / 100.0),
        "ledger_supported": min(1.0, ledger.count("SUPPORTED") / 5.0),
        "ledger_contradicted": min(1.0, ledger.count("CONTRADICTED") / 5.0),
        "ledger_not_established": min(1.0, ledger.count("NOT_ESTABLISHED") / 5.0),
        "error_contradiction": float(error == "CONTRADICTION"),
        "error_attribution": float(error == "ATTRIBUTION"),
        "error_date_quantity": float(error == "DATE_QUANTITY"),
        "error_boundary": float(error == "BOUNDARY"),
        "error_missing_component": float(error == "MISSING_COMPONENT"),
    })
    return values


def contribution(row):
    return float(row["payoffs"]["features"]["potential_contribution"])


def examples(rows, target_kind):
    output = []
    for row in rows:
        if not is_disagreement(row):
            continue
        raw = contribution(row)
        target = raw if target_kind == "mean" else max(0.0, -raw)
        output.append({
            "features": features(row), "action": MODEL_ACTION,
            "target": target,
            # Rare large consequences matter more than nearly-zero changes.
            "weight": 1.0 + 2.0 * min(1.0, abs(raw)),
            "group": int(row["index"]), "key": row["rollout_id"],
        })
    return output


def fit_models(rows):
    mean_data, risk_data = examples(rows, "mean"), examples(rows, "risk")
    if not mean_data:
        raise RuntimeError("No valid typed-A disagreements for V11.8 Gate")
    return (
        fit_action_value_cv(mean_data, (MODEL_ACTION,), FEATURE_NAMES, ALPHAS, folds=FOLDS),
        fit_action_value_cv(risk_data, (MODEL_ACTION,), FEATURE_NAMES, ALPHAS, folds=FOLDS),
    )


def _oof(rows, model, target_kind):
    data = examples(rows, target_kind)
    groups = {int(value["group"]) for value in data}
    folds = min(FOLDS, len(groups))
    output = {}
    for fold in range(folds):
        train = [value for value in data if int(value["group"]) % folds != fold]
        fitted = ActionValueModel((MODEL_ACTION,), FEATURE_NAMES, model.alpha).fit(train)
        for value in data:
            if int(value["group"]) % folds == fold:
                output[value["key"]] = fitted.predict(value["features"])[MODEL_ACTION]
    return output


def oof_predictions(rows, mean_model, risk_model):
    means = _oof(rows, mean_model, "mean")
    risks = _oof(rows, risk_model, "risk")
    return {key: {"mean": means[key], "risk": max(0.0, risks[key])} for key in means}


def full_predictions(rows, mean_model, risk_model):
    return {
        row["rollout_id"]: {
            "mean": mean_model.predict(features(row))[MODEL_ACTION],
            "risk": max(0.0, risk_model.predict(features(row))[MODEL_ACTION]),
        }
        for row in rows if is_disagreement(row)
    }


def apply_gate(row, prediction, margins, risk_multiplier):
    if not is_disagreement(row):
        return materialise_v117(row, row["adversary"])
    action = row["a_action"]
    prediction = prediction or {"mean": -1e9, "risk": 1e9}
    score = float(prediction["mean"]) - float(risk_multiplier) * float(prediction["risk"])
    consensus = (row.get("disagreement_resolution") or {}).get("consensus_candidate")
    winner = "A" if consensus == "A" and score > float(margins[action]) else "P"
    return materialise_v117(
        row, row["adversary"], defense=row.get("defense_packet"),
        passes=row.get("arbitration_passes", []), winner=winner,
        gate={
            "called": True, "typed_partial_pooling": True,
            "predicted_contribution": float(prediction["mean"]),
            "predicted_harm_magnitude": float(prediction["risk"]),
            "risk_multiplier": float(risk_multiplier),
            "risk_adjusted_score": score,
            "typed_accept_margin": float(margins[action]),
            "strict_two_order_consensus": consensus == "A", "winner": winner,
        },
    )


def apply_all(rows, predictions, margins, risk_multiplier):
    return [
        apply_gate(row, predictions.get(row["rollout_id"]), margins, risk_multiplier)
        for row in rows
    ]


def audit(rows):
    counts = Counter()
    contribution_sum = 0.0
    by_action = Counter()
    for row in rows:
        counts["cells"] += 1
        realised = float(row["payoffs"]["features"]["realised_contribution"])
        contribution_sum += realised
        if row["outcome"]["final"].get("label_source") != "A":
            continue
        relation = "useful" if realised > 1e-12 else "harmful" if realised < -1e-12 else "unchanged"
        counts["accepted_a"] += 1
        counts[f"{relation}_accepted"] += 1
        by_action[(row["a_action"], relation)] += 1
    useful, harmful = counts["useful_accepted"], counts["harmful_accepted"]
    precision = useful / max(1, useful + harmful)
    return {
        **dict(counts),
        "accepted_correction_precision": precision,
        "mean_realised_contribution": contribution_sum / max(1, len(rows)),
        "by_action": {
            f"{action}|{relation}": count
            for (action, relation), count in sorted(by_action.items())
        },
        "train_effective_and_safe": bool(
            counts["accepted_a"] >= MIN_GATE_TRAIN_ACCEPTED
            and precision >= MIN_GATE_TRAIN_PRECISION and useful > harmful
            and contribution_sum > 0.0
        ),
        "validation_effective_and_safe": bool(
            useful >= MIN_GATE_VALID_USEFUL
            and precision >= MIN_GATE_VALID_PRECISION and useful > harmful
            and contribution_sum > 0.0
        ),
    }


def select_configuration(rows, predictions):
    candidates = []
    for risk_multiplier in GATE_RISK_MULTIPLIERS:
        for falsify_margin in GATE_MARGINS:
            for boundary_margin in GATE_MARGINS:
                margins = {
                    "A-FALSIFY": falsify_margin,
                    "A-BOUNDARY": boundary_margin,
                }
                materialised = apply_all(rows, predictions, margins, risk_multiplier)
                result = audit(materialised)
                candidates.append({
                    "risk_multiplier": risk_multiplier,
                    "margins": margins, "rows": materialised, "audit": result,
                })
    safe = [value for value in candidates if value["audit"]["train_effective_and_safe"]]
    if safe:
        selected = max(safe, key=lambda value: (
            value["audit"]["mean_realised_contribution"],
            value["audit"]["accepted_correction_precision"],
            value["audit"]["useful_accepted"],
            -value["audit"]["harmful_accepted"],
            value["risk_multiplier"],
        ))
    else:
        selected = next(
            value for value in candidates
            if all(margin >= 1e8 for margin in value["margins"].values())
        )
    summaries = [{
        "risk_multiplier": value["risk_multiplier"],
        "margins": value["margins"], **value["audit"],
    } for value in candidates]
    return selected, summaries
