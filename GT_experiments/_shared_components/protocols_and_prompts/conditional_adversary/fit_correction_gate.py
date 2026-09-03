"""Fit a grouped-OOF safety gate for P-conditioned A corrections."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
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
from .config import ALPHAS, ARTIFACT_DIR, FOLDS, ROLLOUT_DIR
from .payoffs import materialise_v116


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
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
    disagreement_rows = [row for row in rows if is_disagreement(row)]
    group_ids = sorted({int(row["index"]) for row in disagreement_rows})
    folds = min(int(folds), len(group_ids))
    training = examples(rows)
    output = {}
    for fold in range(folds):
        held = [row for row in disagreement_rows if int(row["index"]) % folds == fold]
        train = [row for row in training if int(row["group"]) % folds != fold]
        if not train:
            continue
        model = ActionValueModel(ACTIONS, DECISION_FEATURE_NAMES, alpha).fit(train)
        for row in held:
            output[row["rollout_id"]] = model.predict(features(row))
    return output


def full_predictions(rows, model):
    return {
        row["rollout_id"]: model.predict(features(row))
        for row in rows if is_disagreement(row)
    }


def apply_gate(row, prediction=None):
    if not is_disagreement(row):
        return materialise_v116(
            row, row["adversary"], defense=row.get("defense_packet"),
            passes=row.get("arbitration_passes", []), winner="P",
            gate={"called": False},
        )
    prediction = prediction or {"P": 0.0, "A": -1.0}
    delta = float(prediction["A"] - prediction["P"])
    consensus = (row.get("disagreement_resolution") or {}).get("consensus_candidate")
    winner = "A" if consensus == "A" and delta > 0.0 else "P"
    gate = {
        "called": True,
        "predicted_p_value": float(prediction["P"]),
        "predicted_a_value": float(prediction["A"]),
        "predicted_a_minus_p": delta,
        "strict_two_order_consensus": consensus == "A",
        "winner": winner,
    }
    return materialise_v116(
        row,
        row["adversary"],
        defense=row.get("defense_packet"),
        passes=row.get("arbitration_passes", []),
        winner=winner,
        gate=gate,
    )


def write_rows(path, rows):
    path = Path(path)
    if path.exists():
        path.unlink()
    for row in rows:
        append_jsonl(path, row)


def behaviour_audit(rows):
    counts = Counter()
    by_action = defaultdict(Counter)
    by_claim_action = defaultdict(dict)
    by_claim_p = defaultdict(dict)
    for row in rows:
        counts["cells"] += 1
        a = row["adversary"]
        action = row["a_action"]
        response = a.get("response", "INVALID")
        by_action[action][response] += 1
        by_action[action]["parsed"] += bool(a.get("parsed_ok"))
        by_claim_action[(int(row["index"]), action)][row["p_action"]] = (
            response, a.get("label"), tuple(a.get("evidence", [])), a.get("error_type"),
        )
        by_claim_p[(int(row["index"]), row["p_action"])][action] = (
            response, a.get("label"), tuple(a.get("evidence", [])), a.get("error_type"),
        )
        feature = row["payoffs"]["features"]
        winner = row["outcome"]["final"].get("label_source")
        counts["corrections"] += response == "CORRECT_P"
        counts["confirmations"] += response == "CONFIRM_P"
        counts["potentially_beneficial"] += feature["potential_positive"] > 1.0e-12
        counts["potentially_harmful"] += feature["potential_harmful"] > 1.0e-12
        counts["gate_winner_a"] += winner == "A"
        counts["realised_beneficial"] += feature["realised_positive"] > 1.0e-12
        counts["realised_harmful"] += feature["realised_harmful"] > 1.0e-12
        counts["protocol_invalid"] += not bool(a.get("parsed_ok"))
    p_conditioned_pairs = [value for value in by_claim_action.values() if len(value) == 2]
    strategy_pairs = [value for value in by_claim_p.values() if len(value) == 2]
    useful = counts["realised_beneficial"]
    harmful = counts["realised_harmful"]
    return {
        **dict(counts),
        "a_response_changes_with_p_rate": sum(
            len(set(value.values())) > 1 for value in p_conditioned_pairs
        ) / max(1, len(p_conditioned_pairs)),
        "a_strategies_produce_different_reports_rate": sum(
            len(set(value.values())) > 1 for value in strategy_pairs
        ) / max(1, len(strategy_pairs)),
        "accepted_correction_precision": useful / max(1, useful + harmful),
        "correction_gate_safe": bool(useful >= 1 and useful >= harmful),
        "by_a_action": {
            action: dict(values) for action, values in sorted(by_action.items())
        },
    }


def main():
    args = parse_args()
    train = load_jsonl(args.train)
    valid = load_jsonl(args.valid)
    training = examples(train)
    if not training:
        raise RuntimeError("V11.6 correction gate requires train disagreements")
    model = fit_action_value_cv(
        training, ACTIONS, DECISION_FEATURE_NAMES, ALPHAS, folds=FOLDS,
    )
    train_predictions = oof_predictions(train, model.alpha)
    valid_predictions = full_predictions(valid, model)
    gated_train = [
        apply_gate(row, train_predictions.get(row["rollout_id"])) for row in train
    ]
    gated_valid = [
        apply_gate(row, valid_predictions.get(row["rollout_id"])) for row in valid
    ]
    output_dir = Path(args.output_dir)
    write_rows(output_dir / "train_gated_game.jsonl", gated_train)
    write_rows(output_dir / "valid_gated_game.jsonl", gated_valid)
    summary = {
        "schema_version": SCHEMA_VERSION + "-correction-gate",
        "selection_data": "grouped_train_oof_only",
        "gold_used_only_for_train_value_targets_and_offline_audit": True,
        "model": model.to_dict(),
        "train_oof": behaviour_audit(gated_train),
        "validation": behaviour_audit(gated_valid),
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "correction_gate_summary.json", summary)
    write_json(artifact / "correction_gate_policy.json", {
        "schema_version": summary["schema_version"],
        "actions": list(ACTIONS),
        "accept_a_margin": 0.0,
        "requires_two_order_a_consensus": True,
        "model": model.to_dict(),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

