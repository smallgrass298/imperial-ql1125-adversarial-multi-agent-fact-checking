"""Select the correction acceptance margin using grouped train OOF only."""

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

from . import SCHEMA_VERSION
from .config import (
    ALPHAS,
    ARTIFACT_DIR,
    FOLDS,
    GATE_MARGINS,
    MIN_CORRECTION_PRECISION,
    MIN_TRAIN_USEFUL_ACCEPTS,
    ROLLOUT_DIR,
)
from .repair_protocol import rematerialise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_repaired_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_repaired_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--output-dir", default=str(ROLLOUT_DIR))
    return parser.parse_args()


def is_disagreement(row):
    return bool(
        row["adversary"].get("parsed_ok")
        and row["proposer"].get("label") != row["adversary"].get("label")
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


def oof_predictions(rows, alpha, folds=FOLDS):
    disagreements = [row for row in rows if is_disagreement(row)]
    group_ids = sorted({int(row["index"]) for row in disagreements})
    folds = min(int(folds), len(group_ids))
    training = examples(rows)
    output = {}
    for fold in range(folds):
        train = [row for row in training if int(row["group"]) % folds != fold]
        if not train:
            continue
        model = ActionValueModel(ACTIONS, DECISION_FEATURE_NAMES, alpha).fit(train)
        for row in disagreements:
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
        return rematerialise(row, row["adversary"])
    prediction = prediction or {"P": 0.0, "A": -1.0}
    delta = float(prediction["A"] - prediction["P"])
    consensus = (row.get("disagreement_resolution") or {}).get("consensus_candidate")
    winner = "A" if consensus == "A" and delta > margin else "P"
    output = rematerialise(row, row["adversary"])
    # rematerialise used the raw consensus. Re-materialise with the calibrated
    # winner so the realised-contribution payoff matches deployment.
    from game_theory_experiments_v11_6_conditional_adversary.payoffs import materialise_v116
    output = materialise_v116(
        row,
        row["adversary"],
        defense=row.get("defense_packet"),
        passes=row.get("arbitration_passes", []),
        winner=winner,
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
    output["schema_version"] = SCHEMA_VERSION
    output["payoffs"]["features"]["protocol_invalid_penalty"] = 0.0
    return output


def audit(rows):
    useful = harmful = unchanged = accepted = 0
    total_contribution = 0.0
    for row in rows:
        feature = row["payoffs"]["features"]
        realised = float(feature["realised_contribution"])
        total_contribution += realised
        if row["outcome"]["final"].get("label_source") != "A":
            continue
        accepted += 1
        if realised > 1.0e-12:
            useful += 1
        elif realised < -1.0e-12:
            harmful += 1
        else:
            unchanged += 1
    precision = useful / max(1, useful + harmful)
    safe = harmful == 0 or useful >= harmful
    effective_safe = bool(
        useful >= MIN_TRAIN_USEFUL_ACCEPTS
        and precision >= MIN_CORRECTION_PRECISION
        and useful > harmful
    )
    return {
        "cells": len(rows),
        "accepted_a": accepted,
        "useful_accepted": useful,
        "harmful_accepted": harmful,
        "unchanged_accepted": unchanged,
        "accepted_correction_precision": precision,
        "mean_realised_contribution": total_contribution / max(1, len(rows)),
        "correction_gate_safe": safe,
        "correction_gate_effective_and_safe": effective_safe,
    }


def apply_all(rows, predictions, margin):
    return [
        apply_gate(row, predictions.get(row["rollout_id"]), margin)
        for row in rows
    ]


def choose_margin(train, predictions):
    candidates = []
    for margin in GATE_MARGINS:
        rows = apply_all(train, predictions, margin)
        candidates.append({"margin": margin, "audit": audit(rows), "rows": rows})
    safe = [
        value for value in candidates
        if value["audit"]["correction_gate_effective_and_safe"]
    ]
    if safe:
        selected = max(safe, key=lambda value: (
            value["audit"]["mean_realised_contribution"],
            value["audit"]["useful_accepted"],
            -value["audit"]["harmful_accepted"],
            value["margin"],
        ))
    else:
        selected = next(value for value in candidates if value["margin"] >= 1.0e8)
    return selected, [{
        "margin": value["margin"], **value["audit"],
    } for value in candidates]


def write_rows(path, rows):
    path = Path(path)
    if path.exists():
        path.unlink()
    for row in rows:
        append_jsonl(path, row)


def main():
    args = parse_args()
    train = load_jsonl(args.train)
    valid = load_jsonl(args.valid)
    training = examples(train)
    if not training:
        raise RuntimeError("No valid repaired disagreements for gate training")
    model = fit_action_value_cv(
        training, ACTIONS, DECISION_FEATURE_NAMES, ALPHAS, folds=FOLDS,
    )
    train_predictions = oof_predictions(train, model.alpha)
    valid_predictions = full_predictions(valid, model)
    selected, candidates = choose_margin(train, train_predictions)
    margin = selected["margin"]
    gated_train = selected["rows"]
    gated_valid = apply_all(valid, valid_predictions, margin)
    train_audit = audit(gated_train)
    valid_audit = audit(gated_valid)
    output = Path(args.output_dir)
    write_rows(output / "train_gated_game.jsonl", gated_train)
    write_rows(output / "valid_gated_game.jsonl", gated_valid)
    summary = {
        "schema_version": SCHEMA_VERSION + "-calibrated-gate",
        "selection_data": "grouped_train_oof_only",
        "gold_used_only_for_train_value_targets_margin_selection_and_offline_audit": True,
        "selected_margin": margin,
        "margin_candidates": candidates,
        "model": model.to_dict(),
        "train_oof": train_audit,
        "validation": valid_audit,
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "correction_gate_summary.json", summary)
    write_json(artifact / "correction_gate_policy.json", {
        "schema_version": summary["schema_version"],
        "actions": list(ACTIONS),
        "accept_a_margin": margin,
        "requires_two_order_a_consensus": True,
        "model": model.to_dict(),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

