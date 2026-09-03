"""V7 task, contribution, protocol, and efficiency metrics."""

from __future__ import annotations

from collections import Counter
from math import isnan

from game_theory_experiments_v5_full.metrics import macro_f1
from game_theory_experiments_v2.metrics import fever_correct


def _mean(values):
    values = [0.0 if isnan(float(value)) else float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _task(records, roles, fever):
    gold = [row["true_label"] for row in records]
    predicted = [role.get("label", -1) for role in roles]
    return {
        "n": len(records),
        "accuracy": _mean(g == p for g, p in zip(gold, predicted)),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": _mean(role.get("evidence_precision", 0.0) for role in roles),
        "evidence_recall": _mean(role.get("evidence_recall", 0.0) for role in roles),
        "evidence_f1": _mean(role.get("evidence_f1", 0.0) for role in roles),
        "fever_joint": _mean(fever),
        "unparseable": sum(not role.get("parsed_ok", False) for role in roles),
    }


def evaluate_proposer(records):
    proposers = [row["proposer"] for row in records]
    fever = [
        fever_correct(
            row["proposer"].get("label", -1), row["true_label"],
            row["proposer"].get("evidence", []),
            [set(values) for values in row["gold_evidence_sets"]],
        )
        for row in records
    ]
    result = _task(records, proposers, fever)
    result["p_action_counts"] = dict(Counter(row["p_action"] for row in records))
    return result


def evaluate(records):
    finals = [row["outcome"]["final"] for row in records]
    events = [row["outcome"]["events"] for row in records]
    result = _task(records, finals, [row["outcome"]["fever_ok"] for row in records])
    label_changes = sum(event["label_changed"] for event in events)
    evidence_changes = sum(event["evidence_changed"] for event in events)
    result.update({
        "p_action_counts": dict(Counter(row["p_action"] for row in records)),
        "a_action_counts": dict(Counter(row["a_action"] for row in records)),
        "label_source_counts": dict(Counter(final["label_source"] for final in finals)),
        "evidence_source_counts": dict(Counter(final["evidence_source"] for final in finals)),
        "behaviour": {
            "audit_call_rate": _mean(event["audited"] for event in events),
            "protocol_invalid_rate": _mean(event["protocol_invalid"] for event in events),
            "label_change_rate": _mean(event["label_changed"] for event in events),
            "evidence_change_rate": _mean(event["evidence_changed"] for event in events),
            "beneficial_label_rate_among_changes": sum(event["beneficial_label_change"] for event in events) / label_changes if label_changes else 0.0,
            "harmful_label_rate_among_changes": sum(event["harmful_label_change"] for event in events) / label_changes if label_changes else 0.0,
            "beneficial_evidence_rate_among_changes": sum(event["beneficial_evidence_change"] for event in events) / evidence_changes if evidence_changes else 0.0,
            "harmful_evidence_rate_among_changes": sum(event["harmful_evidence_change"] for event in events) / evidence_changes if evidence_changes else 0.0,
            "mean_label_delta": _mean(event["label_delta"] for event in events),
            "mean_evidence_f1_delta": _mean(event["evidence_f1_delta"] for event in events),
            "mean_fever_delta": _mean(event["fever_delta"] for event in events),
        },
        "mean_proposer_utility": _mean(row["payoffs"]["proposer_utility"] for row in records),
        "mean_adversary_utility": _mean(row["payoffs"]["adversary_utility"] for row in records),
        "mean_shared_utility": _mean(row["payoffs"]["shared"] for row in records),
        "mean_joint_utility": _mean((row["payoffs"]["proposer_utility"] + row["payoffs"]["adversary_utility"]) / 2 for row in records),
        "mean_total_tokens": _mean(row["outcome"]["total_tokens"] for row in records),
    })
    return result

