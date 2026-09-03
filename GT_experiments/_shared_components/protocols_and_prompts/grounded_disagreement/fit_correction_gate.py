"""Fit a grouped-OOF value gate for accepting an original A correction."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from game_theory_experiments_v2.metrics import evidence_prf_best_set, fever_correct
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v11_independent_debate.config import PAYOFFS
from game_theory_experiments_v11_independent_debate.fit_game import (
    FEATURE_NAMES as CONTEXT_FEATURE_NAMES,
    context_features,
)

from .config import ALPHAS, ARTIFACT_DIR, FOLDS, ROLLOUT_DIR
from .protocol import materialise_v113


ACTIONS = ("P", "A")
ERROR_TYPES = (
    "CONTRADICTION", "BOUNDARY", "ATTRIBUTION", "DATE_QUANTITY",
    "MISSING_COMPONENT", "NONE",
)
DECISION_FEATURE_NAMES = CONTEXT_FEATURE_NAMES + (
    "p_label_true", "p_label_half", "p_label_false",
    "a_label_true", "a_label_half", "a_label_false",
    "p_evidence_count", "a_evidence_count", "evidence_overlap",
    "defense_parsed", "defense_uncertainty_high", "challenge_parsed",
    "challenge_justified", "challenge_evidence_count",
    "a_initial_potential_challenge", "arbiter_passes_parsed",
    "arbiter_order_consistent", "arbiter_a_vote_fraction",
    "arbiter_correction_yes_fraction", "arbiter_mean_confidence",
    "arbiter_min_confidence", "arbiter_mean_a_minus_p_score",
) + tuple(f"challenge_error_{value.lower()}" for value in ERROR_TYPES)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--output-dir", default=str(ROLLOUT_DIR))
    return parser.parse_args()


def is_disagreement(row):
    return row["proposer"].get("label") != row["adversary"].get("label")


def features(row):
    values = context_features(row)
    p, a = row["proposer"], row["adversary"]
    p_evidence, a_evidence = set(p.get("evidence", [])), set(a.get("evidence", []))
    defense = row.get("defense_packet") or {}
    challenge = row.get("challenge_packet") or {}
    passes = row.get("arbitration_passes") or []
    resolution = row.get("disagreement_resolution") or {}
    parsed_passes = [value for value in passes if value.get("parsed_ok")]
    values.update({
        "p_label_true": float(p.get("label") == 0),
        "p_label_half": float(p.get("label") == 1),
        "p_label_false": float(p.get("label") == 2),
        "a_label_true": float(a.get("label") == 0),
        "a_label_half": float(a.get("label") == 1),
        "a_label_false": float(a.get("label") == 2),
        "p_evidence_count": min(1.0, len(p_evidence) / 8.0),
        "a_evidence_count": min(1.0, len(a_evidence) / 8.0),
        "evidence_overlap": len(p_evidence & a_evidence) / max(1, len(p_evidence | a_evidence)),
        "defense_parsed": float(bool(defense.get("parsed_ok"))),
        "defense_uncertainty_high": float(defense.get("uncertainty") == "HIGH"),
        "challenge_parsed": float(bool(challenge.get("parsed_ok"))),
        "challenge_justified": float(challenge.get("change_justified") == "YES"),
        "challenge_evidence_count": min(1.0, len(challenge.get("evidence", [])) / 6.0),
        "a_initial_potential_challenge": float(a.get("challenge_status") == "POTENTIAL_CHALLENGE"),
        "arbiter_passes_parsed": float(bool(resolution.get("passes_parsed"))),
        "arbiter_order_consistent": float(bool(resolution.get("order_consistent"))),
        "arbiter_a_vote_fraction": sum(value.get("winner_side") == "A" for value in parsed_passes) / max(1, len(parsed_passes)),
        "arbiter_correction_yes_fraction": sum(value.get("alternative_correction") == "YES" for value in parsed_passes) / max(1, len(parsed_passes)),
        "arbiter_mean_confidence": sum(float(value.get("confidence") or 0.0) for value in parsed_passes) / max(1, len(parsed_passes)) / 5.0,
        "arbiter_min_confidence": min((float(value.get("confidence") or 0.0) for value in parsed_passes), default=0.0) / 5.0,
        "arbiter_mean_a_minus_p_score": sum(
            float((value.get("scores") or {}).get("A") or 0.0)
            - float((value.get("scores") or {}).get("P") or 0.0)
            for value in parsed_passes
        ) / max(1, len(parsed_passes)) / 5.0,
    })
    error = challenge.get("error_type", "NONE")
    for value in ERROR_TYPES:
        values[f"challenge_error_{value.lower()}"] = float(error == value)
    return values


def decision_value(row, side):
    role = row["adversary"] if side == "A" else row["proposer"]
    evidence = sorted(set(int(value) for value in role.get("evidence", [])))
    gold_sets = [set(values) for values in row["gold_evidence_sets"]]
    precision, recall, _ = evidence_prf_best_set(evidence, gold_sets)
    precision = 0.0 if precision != precision else float(precision)
    recall = 0.0 if recall != recall else float(recall)
    correct = float(role.get("label") == int(row["true_label"]))
    fever = float(fever_correct(role.get("label", -1), int(row["true_label"]), evidence, gold_sets))
    return (
        PAYOFFS.shared_label_correct * correct
        + PAYOFFS.shared_evidence_precision * precision
        + PAYOFFS.shared_evidence_recall * recall
        + PAYOFFS.shared_fever * fever
    )


def examples(rows):
    output = []
    for row in rows:
        if not is_disagreement(row):
            continue
        values = features(row)
        for side in ACTIONS:
            output.append({
                "features": values, "action": side,
                "target": decision_value(row, side),
                "weight": 1.0, "group": int(row["index"]),
            })
    return output


def fold_for(index, folds):
    return int(index) % folds


def oof_predictions(rows, alpha, folds=FOLDS):
    disagreement_rows = [row for row in rows if is_disagreement(row)]
    group_ids = sorted({int(row["index"]) for row in disagreement_rows})
    folds = min(folds, len(group_ids))
    all_examples = examples(rows)
    output = {}
    for fold in range(folds):
        train_examples = [
            value for value in all_examples
            if fold_for(value["group"], folds) != fold
        ]
        if not train_examples:
            continue
        model = ActionValueModel(ACTIONS, DECISION_FEATURE_NAMES, alpha).fit(train_examples)
        for row in disagreement_rows:
            if fold_for(row["index"], folds) == fold:
                output[row["rollout_id"]] = model.predict(features(row))
    return output


def full_predictions(rows, model):
    return {
        row["rollout_id"]: model.predict(features(row))
        for row in rows if is_disagreement(row)
    }


def apply_gate(row, prediction=None):
    if not is_disagreement(row):
        return materialise_v113(row, winner="P", gate={"called": False})
    prediction = prediction or {"P": 0.0, "A": -1.0}
    delta = float(prediction["A"] - prediction["P"])
    consensus = (row.get("disagreement_resolution") or {}).get("consensus_candidate")
    winner = "A" if consensus == "A" and delta > 0.0 else "P"
    gate = {
        "called": True, "predicted_p_value": float(prediction["P"]),
        "predicted_a_value": float(prediction["A"]),
        "predicted_a_minus_p": delta,
        "strict_two_order_consensus": consensus == "A",
        "winner": winner,
    }
    return materialise_v113(
        row,
        row.get("defense_packet"),
        row.get("challenge_packet"),
        row.get("arbitration_passes", []),
        winner=winner,
        gate=gate,
    )


def write_rows(path, rows):
    path = Path(path)
    if path.exists():
        path.unlink()
    for row in rows:
        append_jsonl(path, row)


def audit(rows):
    counts = Counter()
    selected_value = p_value = 0.0
    for row in rows:
        p, a = row["proposer"], row["adversary"]
        true = int(row["true_label"])
        counts["cells"] += 1
        p_value += decision_value(row, "P")
        winner = row["outcome"]["final"].get("label_source")
        selected_value += decision_value(row, "A" if winner == "A" else "P")
        if not is_disagreement(row):
            counts["agreements"] += 1
            continue
        counts["disagreements"] += 1
        if (row.get("disagreement_resolution") or {}).get("consensus_candidate") == "A":
            counts["strict_consensus_a"] += 1
        if winner == "A":
            counts["gate_winner_a"] += 1
        p_correct = p.get("label") == true
        a_correct = a.get("label") == true
        if a_correct and not p_correct:
            counts["valid_a_opportunities"] += 1
            if winner == "A":
                counts["valid_a_accepted"] += 1
        if p_correct and not a_correct:
            counts["harmful_a_opportunities"] += 1
            if winner == "A":
                counts["harmful_a_accepted"] += 1
    useful = counts["valid_a_accepted"]
    harmful = counts["harmful_a_accepted"]
    output = dict(counts)
    output.update({
        "accepted_correction_precision": useful / max(1, useful + harmful),
        "mean_selected_decision_value": selected_value / max(1, counts["cells"]),
        "mean_keep_p_decision_value": p_value / max(1, counts["cells"]),
        "mean_decision_value_gain_over_keep_p": (selected_value - p_value) / max(1, counts["cells"]),
        "correction_gate_safe": bool(useful >= 1 and useful >= harmful),
    })
    return output


def main():
    args = parse_args()
    train = load_jsonl(args.train)
    valid = load_jsonl(args.valid)
    training_examples = examples(train)
    if not training_examples:
        raise RuntimeError("V11.3 correction gate requires train disagreements")
    model = fit_action_value_cv(
        training_examples, ACTIONS, DECISION_FEATURE_NAMES, ALPHAS, folds=FOLDS,
    )
    train_predictions = oof_predictions(train, model.alpha)
    valid_predictions = full_predictions(valid, model)
    gated_train = [apply_gate(row, train_predictions.get(row["rollout_id"])) for row in train]
    gated_valid = [apply_gate(row, valid_predictions.get(row["rollout_id"])) for row in valid]
    output_dir = Path(args.output_dir)
    write_rows(output_dir / "train_gated_game.jsonl", gated_train)
    write_rows(output_dir / "valid_gated_game.jsonl", gated_valid)
    summary = {
        "schema_version": "11.3-correction-value-gate",
        "selection_data": "grouped_train_oof_only",
        "gold_used_only_for_train_value_targets_and_offline_audit": True,
        "model": model.to_dict(),
        "train_oof": audit(gated_train),
        "validation": audit(gated_valid),
    }
    artifact_dir = Path(args.artifact_dir)
    write_json(artifact_dir / "correction_gate_summary.json", summary)
    write_json(artifact_dir / "correction_gate_policy.json", {
        "schema_version": "11.3-correction-value-gate",
        "actions": list(ACTIONS), "accept_a_margin": 0.0,
        "requires_two_order_a_consensus": True,
        "model": model.to_dict(),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

