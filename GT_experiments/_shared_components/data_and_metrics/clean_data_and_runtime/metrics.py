"""Task, evidence, behaviour, equilibrium, and efficiency metrics for V6.1."""

from __future__ import annotations

from collections import Counter
from math import isnan

from game_theory_experiments_v5_full.metrics import macro_f1
from game_theory_experiments_v2.metrics import fever_correct


def _mean(values):
    values = [0.0 if isnan(float(value)) else float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _task_metrics(records, finals, fever_flags):
    gold = [row["true_label"] for row in records]
    predicted = [role["label"] for role in finals]
    per_class = {}
    for label, name in ((0, "True"), (1, "Half-True"), (2, "False")):
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(g == label for g in gold),
        }
    return {
        "n": len(records),
        "accuracy": _mean([g == p for g, p in zip(gold, predicted)]),
        "macro_f1": macro_f1(gold, predicted),
        "per_class": per_class,
        "evidence_precision": _mean(role["evidence_precision"] for role in finals),
        "evidence_recall": _mean(role["evidence_recall"] for role in finals),
        "evidence_f1": _mean(role["evidence_f1"] for role in finals),
        "fever_joint": _mean(fever_flags),
        "unparseable": sum(not role.get("parsed_ok", False) for role in finals),
    }


def evaluate_proposer(records):
    """Evaluate the exact selected P reports before any A/J intervention."""
    proposers = [row["proposer"] for row in records]
    fever = [
        float(fever_correct(
            row["proposer"].get("label", -1),
            row["true_label"],
            row["proposer"].get("evidence", []),
            [set(values) for values in row["gold_evidence_sets"]],
        ))
        for row in records
    ]
    result = _task_metrics(records, proposers, fever)
    result["p_action_counts"] = dict(Counter(row["p_action"] for row in records))
    return result


def evaluate(records):
    finals = [row["outcome"]["final"] for row in records]
    events = [row["outcome"]["events"] for row in records]
    challenges = sum(event["challenge"] for event in events)
    p_wrong = sum(row["proposer"]["label"] != row["true_label"] for row in records)
    p_right = len(records) - p_wrong
    flips = sum(event["beneficial_final_change"] or event["harmful_final_change"] for event in events)
    result = _task_metrics(
        records,
        finals,
        [float(row["outcome"]["fever_ok"]) for row in records],
    )
    result.update({
        "p_action_counts": dict(Counter(row["p_action"] for row in records)),
        "a_action_counts": dict(Counter(row["a_action"] for row in records)),
        "source_counts": dict(Counter(row["outcome"]["final"]["source"] for row in records)),
        "behaviour": {
            "agreement_rate": _mean(event["agreement"] for event in events),
            "challenge_rate": _mean(event["challenge"] for event in events),
            "valid_correction_rate_when_p_wrong": sum(event["valid_correction"] for event in events) / p_wrong if p_wrong else 0.0,
            "correct_accept_rate_when_p_right": sum(event["correct_accept"] for event in events) / p_right if p_right else 0.0,
            "baseless_challenge_rate": sum(event["baseless_challenge"] for event in events) / challenges if challenges else 0.0,
            "missed_error_rate_when_p_wrong": sum(event["missed_error"] for event in events) / p_wrong if p_wrong else 0.0,
            "ineffective_challenge_rate_when_p_wrong": sum(event["ineffective_challenge"] for event in events) / p_wrong if p_wrong else 0.0,
            "beneficial_flip_rate": sum(event["beneficial_final_change"] for event in events) / flips if flips else 0.0,
            "harmful_flip_rate": sum(event["harmful_final_change"] for event in events) / flips if flips else 0.0,
            "helpful_repair_rate": _mean(event["helpful_repair"] for event in events),
            "mean_evidence_gain_from_repair": _mean(event.get("evidence_gain", 0.0) for event in events),
            "unhelpful_repair_rate": _mean(event.get("unhelpful_repair", False) for event in events),
            "protocol_invalid_rate": _mean(event["protocol_invalid"] for event in events),
        },
        "mean_proposer_utility": _mean(row["payoffs"]["proposer_utility"] for row in records),
        "mean_adversary_utility": _mean(row["payoffs"]["adversary_utility"] for row in records),
        "mean_shared_utility": _mean(row["payoffs"]["shared"] for row in records),
        "mean_joint_utility": _mean((row["payoffs"]["proposer_utility"] + row["payoffs"]["adversary_utility"]) / 2 for row in records),
        "mean_total_tokens": _mean(row["outcome"]["total_tokens"] for row in records),
        "audit_call_rate": _mean(row["a_action"] != "A-ACCEPT" for row in records),
    })
    return result
