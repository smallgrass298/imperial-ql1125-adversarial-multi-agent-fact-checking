"""Grouped-OOF high-precision correction gate using richer observable features."""

from __future__ import annotations

from collections import Counter

from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v11_3_grounded_disagreement_game.fit_correction_gate import (
    DECISION_FEATURE_NAMES,
    features as base_features,
)
from game_theory_experiments_v11_6_2_derived_response.payoffs import materialise_v1162

from .config import (
    ALPHAS,
    CORRECTION_MARGINS,
    FOLDS,
    MIN_GATE_TRAIN_ACCEPTED,
    MIN_GATE_TRAIN_PRECISION,
    MIN_GATE_VALID_PRECISION,
    MIN_GATE_VALID_USEFUL,
)


LABELS = (0, 1, 2)
EXTRA_FEATURE_NAMES = (
    "a_action_falsify", "a_action_boundary",
    "retry_called", "same_label_error_warning",
    "p_only_evidence_fraction", "a_only_evidence_fraction",
    "evidence_size_delta", "evidence_exact_match",
    "p_reason_length", "a_reason_length", "reason_length_delta",
    "arbiter_a_score_margin_min", "arbiter_a_score_margin_max",
    "arbiter_a_score_margin_range", "arbiter_confidence_range",
    "defense_critique_none",
) + tuple(f"label_transition_{p}_{a}" for p in LABELS for a in LABELS)
FEATURE_NAMES = DECISION_FEATURE_NAMES + EXTRA_FEATURE_NAMES
MODEL_ACTION = "A_DELTA"


def is_disagreement(row):
    adversary = row.get("adversary") or {}
    return bool(
        adversary.get("parsed_ok")
        and row["proposer"].get("label") in LABELS
        and adversary.get("label") in LABELS
        and row["proposer"].get("label") != adversary.get("label")
    )


def features(row):
    values = base_features(row)
    p = row["proposer"]
    a = row["adversary"]
    pe = set(int(value) for value in p.get("evidence", []))
    ae = set(int(value) for value in a.get("evidence", []))
    union = pe | ae
    passes = [
        value for value in row.get("arbitration_passes", [])
        if value.get("parsed_ok")
    ]
    margins = [
        float((value.get("scores") or {}).get("A") or 0.0)
        - float((value.get("scores") or {}).get("P") or 0.0)
        for value in passes
    ]
    confidences = [float(value.get("confidence") or 0.0) for value in passes]
    p_reason = str(p.get("reason", "")).split()
    a_reason = str(a.get("reason", "")).split()
    critique = str((row.get("defense_packet") or {}).get("critique_of_a", "")).strip().upper()
    values.update({
        "a_action_falsify": float(row["a_action"] == "A-FALSIFY"),
        "a_action_boundary": float(row["a_action"] == "A-BOUNDARY"),
        "retry_called": float(bool(a.get("retry_called"))),
        "same_label_error_warning": float("same_label_error_ignored" in a.get("protocol_warnings", [])),
        "p_only_evidence_fraction": len(pe - ae) / max(1, len(union)),
        "a_only_evidence_fraction": len(ae - pe) / max(1, len(union)),
        "evidence_size_delta": max(-1.0, min(1.0, (len(ae) - len(pe)) / 8.0)),
        "evidence_exact_match": float(pe == ae),
        "p_reason_length": min(1.0, len(p_reason) / 120.0),
        "a_reason_length": min(1.0, len(a_reason) / 120.0),
        "reason_length_delta": max(-1.0, min(1.0, (len(a_reason) - len(p_reason)) / 120.0)),
        "arbiter_a_score_margin_min": min(margins, default=-5.0) / 5.0,
        "arbiter_a_score_margin_max": max(margins, default=-5.0) / 5.0,
        "arbiter_a_score_margin_range": (
            max(margins, default=0.0) - min(margins, default=0.0)
        ) / 5.0,
        "arbiter_confidence_range": (
            max(confidences, default=0.0) - min(confidences, default=0.0)
        ) / 5.0,
        "defense_critique_none": float(critique in {"", "NONE", "N/A"}),
    })
    for p_label in LABELS:
        for a_label in LABELS:
            values[f"label_transition_{p_label}_{a_label}"] = float(
                p.get("label") == p_label and a.get("label") == a_label
            )
    return values


def target(row):
    return float(row["payoffs"]["features"]["potential_contribution"])


def examples(rows):
    return [{
        "features": features(row),
        "action": MODEL_ACTION,
        "target": target(row),
        "weight": 1.0 + 2.0 * float(abs(target(row)) > 1.0e-12),
        "group": int(row["index"]),
    } for row in rows if is_disagreement(row)]


def fit_model(rows):
    data = examples(rows)
    if not data:
        raise RuntimeError("No valid A disagreements for correction-gate fitting")
    return fit_action_value_cv(
        data, (MODEL_ACTION,), FEATURE_NAMES, ALPHAS, folds=FOLDS,
    )


def fold_for(index, folds=FOLDS):
    return int(index) % int(folds)


def oof_predictions(rows, alpha):
    disagreement = [row for row in rows if is_disagreement(row)]
    group_ids = {int(row["index"]) for row in disagreement}
    folds = min(FOLDS, len(group_ids))
    data = examples(rows)
    output = {}
    for fold in range(folds):
        training = [row for row in data if fold_for(row["group"], folds) != fold]
        model = ActionValueModel((MODEL_ACTION,), FEATURE_NAMES, alpha).fit(training)
        for row in disagreement:
            if fold_for(row["index"], folds) == fold:
                output[row["rollout_id"]] = model.predict(features(row))[MODEL_ACTION]
    return output


def full_predictions(rows, model):
    return {
        row["rollout_id"]: model.predict(features(row))[MODEL_ACTION]
        for row in rows if is_disagreement(row)
    }


def apply_gate(row, prediction, margin):
    if not is_disagreement(row):
        return materialise_v1162(row, row["adversary"])
    resolution = row.get("disagreement_resolution") or {}
    strict_consensus = resolution.get("consensus_candidate") == "A"
    accept = bool(strict_consensus and float(prediction if prediction is not None else -1e9) > margin)
    winner = "A" if accept else "P"
    return materialise_v1162(
        row,
        row["adversary"],
        defense=row.get("defense_packet"),
        passes=row.get("arbitration_passes", []),
        winner=winner,
        gate={
            "called": True,
            "predicted_a_contribution": float(prediction if prediction is not None else -1e9),
            "accept_margin": float(margin),
            "strict_two_order_consensus": strict_consensus,
            "winner": winner,
        },
    )


def apply_all(rows, predictions, margin):
    return [
        apply_gate(row, predictions.get(row["rollout_id"]), margin) for row in rows
    ]


def audit(rows):
    counts = Counter()
    total = 0.0
    by_action = Counter()
    for row in rows:
        counts["cells"] += 1
        realised = float(row["payoffs"]["features"]["realised_contribution"])
        total += realised
        if row["outcome"]["final"].get("label_source") != "A":
            continue
        counts["accepted_a"] += 1
        relation = "useful" if realised > 1e-12 else "harmful" if realised < -1e-12 else "unchanged"
        counts[f"{relation}_accepted"] += 1
        by_action[(row["a_action"], relation)] += 1
    useful = counts["useful_accepted"]
    harmful = counts["harmful_accepted"]
    precision = useful / max(1, useful + harmful)
    return {
        **dict(counts),
        "accepted_correction_precision": precision,
        "mean_realised_contribution": total / max(1, len(rows)),
        "by_action": {
            f"{action}|{relation}": count
            for (action, relation), count in sorted(by_action.items())
        },
        "train_effective_and_safe": bool(
            counts["accepted_a"] >= MIN_GATE_TRAIN_ACCEPTED
            and precision >= MIN_GATE_TRAIN_PRECISION
            and useful > harmful
        ),
        "validation_effective_and_safe": bool(
            useful >= MIN_GATE_VALID_USEFUL
            and precision >= MIN_GATE_VALID_PRECISION
            and useful > harmful
        ),
    }


def select_margin(rows, predictions):
    candidates = []
    for margin in CORRECTION_MARGINS:
        materialised = apply_all(rows, predictions, margin)
        candidates.append({"margin": margin, "rows": materialised, "audit": audit(materialised)})
    safe = [value for value in candidates if value["audit"]["train_effective_and_safe"]]
    if safe:
        selected = max(safe, key=lambda value: (
            value["audit"]["mean_realised_contribution"],
            value["audit"]["accepted_correction_precision"],
            value["audit"]["useful_accepted"],
            value["margin"],
        ))
    else:
        selected = next(value for value in candidates if value["margin"] >= 1e8)
    return selected, [{"margin": value["margin"], **value["audit"]} for value in candidates]
