"""Fit the established grouped-OOF gate without reparsing typed certificates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v11_3_grounded_disagreement_game.fit_correction_gate import (
    ACTIONS,
    DECISION_FEATURE_NAMES,
    decision_value,
    features,
)
from game_theory_experiments_v11_6_1_protocol_repair.config import (
    ALPHAS,
    FOLDS,
    GATE_MARGINS,
    MIN_CORRECTION_PRECISION,
    MIN_TRAIN_USEFUL_ACCEPTS,
)

from .payoffs import materialise_v117


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def is_disagreement(row):
    a = row.get("adversary") or {}
    return bool(
        a.get("typed_certificate_valid")
        and row["proposer"].get("label") in {0, 1, 2}
        and a.get("label") in {0, 1, 2}
        and row["proposer"].get("label") != a.get("label")
    )


def examples(rows):
    output = []
    for row in rows:
        if not is_disagreement(row):
            continue
        values = features(row)
        for side in ACTIONS:
            output.append({
                "features": values,
                "action": side,
                "target": decision_value(row, side),
                "weight": 1.0,
                "group": int(row["index"]),
            })
    return output


def oof_predictions(rows, alpha):
    disagreement = [row for row in rows if is_disagreement(row)]
    group_ids = {int(row["index"]) for row in disagreement}
    folds = min(FOLDS, len(group_ids))
    data = examples(rows)
    output = {}
    for fold in range(folds):
        training = [value for value in data if int(value["group"]) % folds != fold]
        if not training:
            continue
        model = ActionValueModel(ACTIONS, DECISION_FEATURE_NAMES, alpha).fit(training)
        for row in disagreement:
            if int(row["index"]) % folds == fold:
                output[row["rollout_id"]] = model.predict(features(row))
    return output


def full_predictions(rows, model):
    return {
        row["rollout_id"]: model.predict(features(row))
        for row in rows if is_disagreement(row)
    }


def apply_gate(row, prediction, margin):
    if not is_disagreement(row):
        return materialise_v117(row, row["adversary"])
    prediction = prediction or {"P": 0.0, "A": -1.0}
    delta = float(prediction["A"] - prediction["P"])
    consensus = (row.get("disagreement_resolution") or {}).get("consensus_candidate")
    winner = "A" if consensus == "A" and delta > margin else "P"
    return materialise_v117(
        row, row["adversary"], defense=row.get("defense_packet"),
        passes=row.get("arbitration_passes", []), winner=winner,
        gate={
            "called": True,
            "predicted_p_value": float(prediction["P"]),
            "predicted_a_value": float(prediction["A"]),
            "predicted_a_minus_p": delta,
            "accept_margin": float(margin),
            "strict_two_order_consensus": consensus == "A",
            "winner": winner,
        },
    )


def apply_all(rows, predictions, margin):
    return [apply_gate(row, predictions.get(row["rollout_id"]), margin) for row in rows]


def audit(rows):
    useful = harmful = unchanged = accepted = 0
    contribution = 0.0
    for row in rows:
        realised = float(row["payoffs"]["features"]["realised_contribution"])
        contribution += realised
        if row["outcome"]["final"].get("label_source") != "A":
            continue
        accepted += 1
        useful += realised > 1e-12
        harmful += realised < -1e-12
        unchanged += abs(realised) <= 1e-12
    precision = useful / max(1, useful + harmful)
    return {
        "cells": len(rows),
        "accepted_a": accepted,
        "useful_accepted": useful,
        "harmful_accepted": harmful,
        "unchanged_accepted": unchanged,
        "accepted_correction_precision": precision,
        "mean_realised_contribution": contribution / max(1, len(rows)),
        "correction_gate_safe": harmful == 0 or useful >= harmful,
        "correction_gate_effective_and_safe": bool(
            useful >= MIN_TRAIN_USEFUL_ACCEPTS
            and precision >= MIN_CORRECTION_PRECISION
            and useful > harmful
        ),
    }


def choose_margin(train, predictions):
    candidates = []
    for margin in GATE_MARGINS:
        rows = apply_all(train, predictions, margin)
        candidates.append({"margin": margin, "rows": rows, "audit": audit(rows)})
    safe = [row for row in candidates if row["audit"]["correction_gate_effective_and_safe"]]
    selected = max(safe, key=lambda row: (
        row["audit"]["mean_realised_contribution"],
        row["audit"]["useful_accepted"],
        -row["audit"]["harmful_accepted"], row["margin"],
    )) if safe else next(row for row in candidates if row["margin"] >= 1e8)
    return selected, [{"margin": row["margin"], **row["audit"]} for row in candidates]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    for row in rows:
        append_jsonl(path, row)


def main():
    args = parse_args()
    train, valid = load_jsonl(args.train), load_jsonl(args.valid)
    data = examples(train)
    if not data:
        raise RuntimeError("No valid typed-A label disagreements for gate training")
    model = fit_action_value_cv(data, ACTIONS, DECISION_FEATURE_NAMES, ALPHAS, folds=FOLDS)
    train_predictions = oof_predictions(train, model.alpha)
    valid_predictions = full_predictions(valid, model)
    selected, candidates = choose_margin(train, train_predictions)
    margin = selected["margin"]
    train_rows = selected["rows"]
    valid_rows = apply_all(valid, valid_predictions, margin)
    output = Path(args.output_dir)
    write_rows(output / "train_gated_game.jsonl", train_rows)
    write_rows(output / "valid_gated_game.jsonl", valid_rows)
    summary = {
        "schema_version": "11.7-native-typed-calibrated-gate",
        "typed_certificates_are_not_reparsed_as_legacy_protocol": True,
        "selection_data": "grouped_train_oof_only",
        "gold_used_only_for_train_value_targets_margin_selection_and_offline_audit": True,
        "selected_margin": margin,
        "margin_candidates": candidates,
        "model": model.to_dict(),
        "train_oof": audit(train_rows),
        "validation": audit(valid_rows),
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "correction_gate_summary.json", summary)
    write_json(artifact / "correction_gate_policy.json", {
        "schema_version": summary["schema_version"],
        "actions": list(ACTIONS), "accept_a_margin": margin,
        "requires_two_order_a_consensus": True, "model": model.to_dict(),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
