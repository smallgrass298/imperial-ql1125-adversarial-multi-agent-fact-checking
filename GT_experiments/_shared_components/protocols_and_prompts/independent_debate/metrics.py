"""Task, behaviour, and utility metrics for V11 selected cells."""

from __future__ import annotations

from collections import Counter

from game_theory_experiments_v5_full.metrics import macro_f1


def mean(values):
    values = list(values)
    return sum(float(value) for value in values) / len(values) if values else 0.0


def evaluate(records):
    finals = [row["outcome"]["final"] for row in records]
    gold = [int(row["true_label"]) for row in records]
    predicted = [int(final.get("label", -1)) for final in finals]
    events = [row["outcome"]["events"] for row in records]
    return {
        "n": len(records),
        "accuracy": mean(left == right for left, right in zip(gold, predicted)),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": mean(final.get("evidence_precision", 0.0) for final in finals),
        "evidence_recall": mean(final.get("evidence_recall", 0.0) for final in finals),
        "evidence_f1": mean(final.get("evidence_f1", 0.0) for final in finals),
        "fever_joint": mean(row["outcome"]["fever_ok"] for row in records),
        "p_action_counts": dict(Counter(row["p_action"] for row in records)),
        "a_action_counts": dict(Counter(row["a_action"] for row in records)),
        "winner_counts": dict(Counter(final.get("label_source", "UNKNOWN") for final in finals)),
        "evidence_action_counts": dict(Counter(final.get("evidence_source", "UNKNOWN") for final in finals)),
        "behaviour": {
            "label_disagreement_rate": mean(event["label_disagreement"] for event in events),
            "conditional_rebuttal_rate": mean(event["rebuttal_called"] for event in events),
            "valid_correction_opportunity_rate": mean(event["valid_correction_opportunity"] for event in events),
            "baseless_adversary_disagreement_rate": mean(event["baseless_adversary_disagreement"] for event in events),
            "judge_parse_failure_rate": mean(event["judge_parse_failure"] for event in events),
        },
        "mean_proposer_utility": mean(row["payoffs"]["proposer_utility"] for row in records),
        "mean_adversary_utility": mean(row["payoffs"]["adversary_utility"] for row in records),
        "mean_shared_utility": mean(row["payoffs"]["shared"] for row in records),
        "mean_joint_utility": mean(row["payoffs"]["joint_utility"] for row in records),
        "mean_total_tokens": mean(row["outcome"]["total_tokens"] for row in records),
    }
