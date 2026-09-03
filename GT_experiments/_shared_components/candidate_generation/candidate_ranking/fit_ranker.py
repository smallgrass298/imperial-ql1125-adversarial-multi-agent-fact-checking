"""Train-only grouped ranking of atomic evidence edits, then validate once."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v8_evidence_game.runtime import load_jsonl, write_json
from game_theory_experiments_v8_3_causal_audit.audit import (
    DEFAULT_SOURCE, TASK_KEYS, _clean_split, _delta, _groups, aggregate,
    gold_edit_oracle, proposer_result, _evidence_result,
)

from . import SCHEMA_VERSION
from .features import FEATURE_NAMES, candidate_features


PACKAGE = Path(__file__).resolve().parent
ACTIONS = ("ADD", "REMOVE")
ALPHAS = (3.0, 10.0, 30.0, 100.0)
THRESHOLDS = (-0.02, 0.0, 0.01, 0.02, 0.04, 0.06)
MAX_EDITS_GRID = (1, 2, 3)


def _result_for_edit(row, action, indices):
    base = proposer_result(row)
    evidence = set(base["evidence"])
    if action == "ADD":
        evidence |= set(indices)
    elif action == "REMOVE":
        evidence -= set(indices)
    else:
        raise KeyError(action)
    return _evidence_result(row, base["label"], evidence, "RANKER", f"A-{action}")


def _target(candidate, base):
    return (
        candidate["evidence_f1"] - base["evidence_f1"]
        + 0.50 * (int(candidate["fever_ok"]) - int(base["fever_ok"]))
        + 0.15 * (candidate["evidence_precision"] - base["evidence_precision"])
        + 0.15 * (candidate["evidence_recall"] - base["evidence_recall"])
    )


def examples(groups):
    output = []
    for index, cells in groups.items():
        row = cells["A-ACCEPT"]
        base = proposer_result(row)
        visible = set(row["visible_evidence_indices"])
        selected = set(base["evidence"])
        for action, candidates in (
            ("ADD", sorted(visible - selected)),
            ("REMOVE", sorted(selected) if len(selected) > 1 else []),
        ):
            for candidate_index in candidates:
                result = _result_for_edit(row, action, [candidate_index])
                target = _target(result, base)
                output.append({
                    "features": candidate_features(row, candidate_index),
                    "action": action,
                    "target": target,
                    "weight": 4.0 if target > 1e-12 else (1.5 if target < -1e-12 else 0.5),
                    "group": index,
                    "candidate_index": candidate_index,
                })
    if not output:
        raise RuntimeError("No atomic candidates were constructed")
    return output


def _model_oof(train_examples, alpha, folds=5):
    predictions = {}
    groups = sorted({int(row["group"]) for row in train_examples})
    folds = min(folds, len(groups))
    for fold in range(folds):
        fitted = ActionValueModel(ACTIONS, FEATURE_NAMES, alpha).fit([
            row for row in train_examples if int(row["group"]) % folds != fold
        ])
        for row in train_examples:
            if int(row["group"]) % folds == fold:
                key = (int(row["group"]), row["action"], int(row["candidate_index"]))
                predictions[key] = fitted.predict(row["features"])[row["action"]]
    return predictions


def _predictions_for_groups(groups, model=None, oof=None):
    result = {}
    for index, cells in groups.items():
        row = cells["A-ACCEPT"]
        base = proposer_result(row)
        visible = set(row["visible_evidence_indices"])
        selected = set(base["evidence"])
        values = {action: [] for action in ACTIONS}
        for action, candidates in (
            ("ADD", sorted(visible - selected)),
            ("REMOVE", sorted(selected) if len(selected) > 1 else []),
        ):
            for candidate_index in candidates:
                features = candidate_features(row, candidate_index)
                if oof is not None:
                    score = oof[(index, action, candidate_index)]
                else:
                    score = model.predict(features)[action]
                values[action].append((float(score), candidate_index))
            values[action].sort(reverse=True)
        result[index] = values
    return result


def choose(row, predictions, threshold, max_edits):
    options = [(0.0, "ACCEPT", [], proposer_result(row))]
    for action in ACTIONS:
        eligible = [(score, index) for score, index in predictions[action] if score > threshold]
        for count in range(1, min(max_edits, len(eligible)) + 1):
            chosen = eligible[:count]
            score = sum(value for value, _ in chosen)
            indices = [index for _, index in chosen]
            options.append((score, action, indices, _result_for_edit(row, action, indices)))
    # Selection uses predicted scores only. Gold-dependent metrics in the result
    # are evaluated after the choice and never enter this comparison.
    return max(options, key=lambda value: (value[0], -len(value[2]), value[1]))


def evaluate_policy(groups, predictions, threshold, max_edits):
    results = []
    traces = []
    for index, cells in sorted(groups.items()):
        row = cells["A-ACCEPT"]
        score, action, indices, result = choose(row, predictions[index], threshold, max_edits)
        results.append(result)
        traces.append({"index": index, "action": action, "indices": indices, "predicted_total_gain": score})
    return aggregate(results), traces


def select_train_oof(groups, predictions):
    baseline = aggregate([proposer_result(cells["A-ACCEPT"]) for cells in groups.values()])
    candidates = []
    for threshold in THRESHOLDS:
        for max_edits in MAX_EDITS_GRID:
            metrics, traces = evaluate_policy(groups, predictions, threshold, max_edits)
            action_counts = Counter(row["action"] for row in traces)
            safe = (
                metrics["evidence_f1"] >= baseline["evidence_f1"] - 1e-12
                and metrics["fever_joint"] >= baseline["fever_joint"] - 1e-12
                and sum(action != "ACCEPT" for action in action_counts) > 0
            )
            candidates.append({
                "threshold": threshold, "max_edits": max_edits, "safe": safe,
                "metrics": metrics, "minus_p_only": _delta(metrics, baseline),
                "action_counts": dict(action_counts),
            })
    safe = [row for row in candidates if row["safe"]]
    selected = max(
        safe or candidates,
        key=lambda row: (
            row["metrics"]["evidence_f1"], row["metrics"]["fever_joint"],
            row["metrics"]["evidence_precision"], row["metrics"]["evidence_recall"],
        ),
    )
    return selected, candidates, baseline


def _capture(gain, upper):
    return gain / upper if upper > 1e-12 else 0.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(DEFAULT_SOURCE / "rollouts" / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(DEFAULT_SOURCE / "rollouts" / "valid_game.jsonl"))
    parser.add_argument("--output", default=str(PACKAGE / "artifacts" / "candidate_ranker_summary.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    valid = _clean_split(raw_valid)
    valid_keys = {row["claim_key"] for row in valid}
    train = _clean_split(raw_train, valid_keys)
    train_groups, valid_groups = _groups(train), _groups(valid)
    train_examples = examples(train_groups)
    model = fit_action_value_cv(train_examples, ACTIONS, FEATURE_NAMES, ALPHAS)
    oof = _model_oof(train_examples, model.alpha)
    oof_predictions = _predictions_for_groups(train_groups, oof=oof)
    selected, candidates, train_baseline = select_train_oof(train_groups, oof_predictions)
    valid_predictions = _predictions_for_groups(valid_groups, model=model)
    valid_metrics, valid_traces = evaluate_policy(
        valid_groups, valid_predictions, selected["threshold"], selected["max_edits"],
    )
    valid_base_results = [proposer_result(cells["A-ACCEPT"]) for cells in valid_groups.values()]
    valid_base = aggregate(valid_base_results)
    valid_gold = aggregate([
        gold_edit_oracle(cells["A-ACCEPT"], 3, "f1_first")
        for cells in valid_groups.values()
    ])
    valid_gain = valid_metrics["evidence_f1"] - valid_base["evidence_f1"]
    gold_gain = valid_gold["evidence_f1"] - valid_base["evidence_f1"]
    ready = (
        selected["safe"]
        and valid_metrics["evidence_f1"] > valid_base["evidence_f1"]
        and valid_metrics["fever_joint"] >= valid_base["fever_joint"]
        and len(valid_metrics.get("action_counts", {})) >= 2
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "purpose": "offline gold-free candidate-ranking feasibility; not a final game",
        "gold_used_for_train_targets_only": True,
        "validation_features_are_gold_free": True,
        "no_model_calls": True,
        "clean_train_claims": len(train_groups),
        "clean_valid_claims": len(valid_groups),
        "atomic_train_candidates": len(train_examples),
        "model": model.to_dict(),
        "train_oof_selected": selected,
        "train_oof_candidates": candidates,
        "train_p_only": train_baseline,
        "validation": {
            "p_only": valid_base,
            "ranker": valid_metrics,
            "gold_action_space_f1_oracle": valid_gold,
            "ranker_minus_p_only": _delta(valid_metrics, valid_base),
            "gold_minus_p_only": _delta(valid_gold, valid_base),
            "evidence_f1_oracle_gain_captured": _capture(valid_gain, gold_gain),
            "action_counts": dict(Counter(row["action"] for row in valid_traces)),
            "mean_edits_when_active": (
                sum(len(row["indices"]) for row in valid_traces if row["action"] != "ACCEPT")
                / max(1, sum(row["action"] != "ACCEPT" for row in valid_traces))
            ),
        },
        "ready_to_use_as_A_candidate_generator": ready,
        "next_step_rule": (
            "If ready, expose ranked candidates to A and recollect only A/Verifier. "
            "If not ready, add semantic/NLI candidate features before any LLM recollection."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, summary)
    print(json.dumps(summary["validation"], indent=2))
    print(f"READY_TO_USE_AS_A_CANDIDATE_GENERATOR={ready}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

