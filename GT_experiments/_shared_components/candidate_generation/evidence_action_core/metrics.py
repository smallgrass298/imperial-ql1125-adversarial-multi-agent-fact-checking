"""Task and audit behaviour metrics for V8."""

from __future__ import annotations

from collections import Counter
from math import isnan

from game_theory_experiments_v2.metrics import fever_correct
from game_theory_experiments_v5_full.metrics import macro_f1


def _mean(values):
    values = [0.0 if isnan(float(value)) else float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _task(records, roles, fever):
    gold = [int(row["true_label"]) for row in records]
    predicted = [int(role.get("label", -1)) for role in roles]
    return {
        "n": len(records), "accuracy": _mean(g == p for g, p in zip(gold, predicted)),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": _mean(role.get("evidence_precision", 0.0) for role in roles),
        "evidence_recall": _mean(role.get("evidence_recall", 0.0) for role in roles),
        "evidence_f1": _mean(role.get("evidence_f1", 0.0) for role in roles),
        "fever_joint": _mean(fever),
    }


def evaluate_proposer(records):
    proposers = [row["proposer"] for row in records]
    fever = [
        fever_correct(row["proposer"].get("label", -1), row["true_label"],
                      row["proposer"].get("evidence", []),
                      [set(values) for values in row["gold_evidence_sets"]])
        for row in records
    ]
    return _task(records, proposers, fever)


def evaluate(records):
    finals = [row["outcome"]["final"] for row in records]
    events = [row["outcome"]["events"] for row in records]
    result = _task(records, finals, [row["outcome"]["fever_ok"] for row in records])
    audits = [event for event in events if event["audited"]]
    accepted = [event for event in audits if event["accepted"]]
    result.update({
        "a_action_counts": dict(Counter(row["a_action"] for row in records)),
        "source_counts": dict(Counter(event["source"] for event in events)),
        "behaviour": {
            "audit_rate": len(audits) / len(events) if events else 0.0,
            "proposal_rate_among_audits": _mean(event["proposed"] for event in audits),
            "accept_rate_among_audits": len(accepted) / len(audits) if audits else 0.0,
            "protocol_invalid_rate": _mean(event["protocol_invalid"] for event in audits),
            "harmful_rate_among_audits": _mean(event["harmful"] for event in audits),
            "beneficial_rate_among_audits": _mean(event["beneficial"] for event in audits),
            "mean_label_delta": _mean(event["label_delta"] for event in events),
            "mean_evidence_precision_delta": _mean(event["evidence_precision_delta"] for event in events),
            "mean_evidence_recall_delta": _mean(event["evidence_recall_delta"] for event in events),
            "mean_evidence_f1_delta": _mean(event["evidence_f1_delta"] for event in events),
            "mean_fever_delta": _mean(event["fever_delta"] for event in events),
            "mean_a_local": _mean(row["payoffs"]["a_local"] for row in records),
        },
        "mean_joint_utility": _mean(
            (row["payoffs"]["proposer_utility"] + row["payoffs"]["adversary_utility"]) / 2
            for row in records
        ),
        "mean_total_tokens": _mean(row["outcome"].get("total_tokens", 0) for row in records),
    })
    return result

