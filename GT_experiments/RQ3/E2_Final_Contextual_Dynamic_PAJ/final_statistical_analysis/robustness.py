"""Predeclared multi-seed robustness audit of the frozen V15 learning procedure."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from game_theory_experiments_v15_final_dynamic_paj.analyze import (
    best_fixed,
    deploy_from_predictions,
    fit_value_models,
    group_cells,
    oof_predictions,
    policy_summary,
    predict_claim,
    select_margins,
)
from game_theory_experiments_v15_final_dynamic_paj.io_utils import load_jsonl, write_json

from .config import ARTIFACTS, ROBUSTNESS_SEEDS, TABLES, V15


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(V15 / "rollouts/train_game.jsonl"))
    parser.add_argument("--valid", default=str(V15 / "rollouts/valid_game.jsonl"))
    parser.add_argument("--output", default=str(ARTIFACTS / "seed_robustness.json"))
    parser.add_argument("--csv", default=str(TABLES / "seed_robustness.csv"))
    parser.add_argument("--seeds", default=",".join(map(str, ROBUSTNESS_SEEDS)))
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def _mean(values):
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(train_raw, valid_raw, seeds=ROBUSTNESS_SEEDS, folds=5):
    train, valid = group_cells(train_raw), group_cells(valid_raw)
    if set(train) & set(valid):
        raise ValueError("train/validation overlap")
    fixed_pair, _ = best_fixed(train)
    fixed_valid = [valid[key][fixed_pair] for key in sorted(valid)]
    # The full-data fitted models are deterministic and shared by all seeds;
    # only grouped OOF margin selection changes with the predeclared seed.
    p_models, a_models = fit_value_models(train)
    valid_predictions = {
        key: predict_claim(cells, p_models, a_models) for key, cells in valid.items()
    }
    rows = []
    for seed in seeds:
        oof, _ = oof_predictions(train, folds, int(seed))
        selected, _ = select_margins(train, oof, fixed_pair)
        p_margin = float(selected["p_switch_margin"])
        a_margin = float(selected["a_active_margin"])
        deployed = deploy_from_predictions(valid, valid_predictions, fixed_pair, p_margin, a_margin)
        summary = policy_summary(deployed, fixed_valid)
        metrics = summary["dynamic"]
        rows.append({
            "seed": int(seed),
            "p_margin": p_margin,
            "a_margin": a_margin,
            "train_oof_ready": bool(selected["summary"]["ready"]),
            "validation_ready": bool(summary["ready"]),
            "validation_genuinely_dynamic": bool(summary["genuinely_dynamic"]),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "evidence_f1": metrics["evidence_f1"],
            "fever_joint": metrics["fever_joint"],
            "mean_joint_utility": metrics["mean_joint_utility"],
            "delta_accuracy_vs_same_p": summary["dynamic_minus_same_p"]["accuracy"],
            "delta_macro_f1_vs_same_p": summary["dynamic_minus_same_p"]["macro_f1"],
            "delta_evidence_f1_vs_same_p": summary["dynamic_minus_same_p"]["evidence_f1"],
            "delta_fever_vs_same_p": summary["dynamic_minus_same_p"]["fever_joint"],
            "p_direct": metrics["p_action_counts"].get("P-DIRECT", 0),
            "p_decompose": metrics["p_action_counts"].get("P-DECOMPOSE", 0),
            "a_accept": metrics["a_action_counts"].get("A-ACCEPT", 0),
            "a_label": metrics["a_action_counts"].get("A-LABEL-CHALLENGE", 0),
            "a_evidence": metrics["a_action_counts"].get("A-EVIDENCE-CHALLENGE", 0),
        })
    summary = {
        "schema_version": "v15-seed-robustness-1",
        "predeclared_seeds": list(map(int, seeds)),
        "validation_is_never_used_to_select_a_seed": True,
        "fixed_reference": list(fixed_pair),
        "runs": rows,
        "aggregate": {
            "runs": len(rows),
            "train_oof_ready_count": sum(row["train_oof_ready"] for row in rows),
            "validation_ready_count": sum(row["validation_ready"] for row in rows),
            "genuinely_dynamic_count": sum(row["validation_genuinely_dynamic"] for row in rows),
            "all_accept_count": sum(row["a_accept"] == len(valid) for row in rows),
            "mean_delta_accuracy_vs_same_p": _mean(row["delta_accuracy_vs_same_p"] for row in rows),
            "mean_delta_macro_f1_vs_same_p": _mean(row["delta_macro_f1_vs_same_p"] for row in rows),
            "mean_delta_evidence_f1_vs_same_p": _mean(row["delta_evidence_f1_vs_same_p"] for row in rows),
            "mean_delta_fever_vs_same_p": _mean(row["delta_fever_vs_same_p"] for row in rows),
            "selected_margin_counts": dict(Counter(
                f"P={row['p_margin']}|A={row['a_margin']}" for row in rows
            )),
        },
        "interpretation": (
            "This audit estimates sensitivity to grouped-fold assignment. Seeds are all reported; "
            "none is selected using validation performance."
        ),
    }
    return summary


def main():
    args = parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    result = run(load_jsonl(args.train), load_jsonl(args.valid), seeds, args.folds)
    write_json(args.output, result)
    _write_csv(args.csv, result["runs"])
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()

