"""Task, behaviour, and utility summaries for offline-materialised V13 rows."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

from game_theory_experiments_v5_full.metrics import macro_f1


TASK_KEYS = (
    "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
    "evidence_f1", "fever_joint",
)
UTILITY_KEYS = (
    "mean_proposer_utility", "mean_adversary_utility",
    "mean_shared_utility", "mean_joint_utility",
)


def mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _require_materialised(row: Mapping):
    if row.get("phase") != "offline_materialised" or "offline_gold" not in row:
        raise ValueError("V13 metrics require offline-materialised records")


def _finals(records, source):
    if source == "final":
        return [row["outcome"]["final"] for row in records]
    if source == "proposer":
        return [row["role_metrics"]["proposer"] for row in records]
    if source == "adversary":
        return [row["role_metrics"]["adversary"] for row in records]
    raise ValueError(f"Unknown source {source!r}")


def evaluate(records, source: str = "final") -> dict:
    """Aggregate task metrics plus V13 behaviour and utility diagnostics."""

    records = list(records)
    for row in records:
        _require_materialised(row)
    finals = _finals(records, source)
    gold = [int(row["offline_gold"]["true_label"]) for row in records]
    predicted = [int(final.get("label", -1)) for final in finals]
    result = {
        "n": len(records),
        "accuracy": mean(left == right for left, right in zip(gold, predicted)),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": mean(final.get("evidence_precision", 0.0) for final in finals),
        "evidence_recall": mean(final.get("evidence_recall", 0.0) for final in finals),
        "evidence_f1": mean(final.get("evidence_f1", 0.0) for final in finals),
        "fever_joint": mean(final.get("fever_ok", False) for final in finals),
        "p_bond_counts": dict(Counter(row.get("p_bond", "UNKNOWN") for row in records)),
        "a_action_counts": dict(Counter(
            str((row.get("adversary") or {}).get(
                "action", (row.get("adversary") or {}).get("decision", "UNKNOWN")
            )).upper()
            for row in records
        )),
    }
    if source != "final":
        result["source_counts"] = {source.upper(): len(records)}
        return result

    events = [row["outcome"]["events"] for row in records]
    challenges = [event for event in events if event["a_challenged"]]
    overrides = [event for event in events if event["a_selected"]]
    useful_overrides = sum(event["realised_benefit"] for event in overrides)
    harmful_overrides = sum(event["realised_harm"] for event in overrides)
    result.update({
        "source_counts": dict(Counter(
            final.get("label_source", "UNKNOWN") for final in finals
        )),
        "behaviour": {
            "high_bond_rate": mean(row.get("p_bond") == "HIGH-BOND" for row in records),
            "low_bond_rate": mean(row.get("p_bond") == "LOW-BOND" for row in records),
            "a_accept_rate": mean(event["a_accepted"] for event in events),
            "a_challenge_rate": mean(event["a_challenged"] for event in events),
            "a_protocol_invalid_rate": mean(event["a_protocol_invalid"] for event in events),
            "judge_call_rate": mean(event["judge_called"] for event in events),
            "judge_parse_failure_rate": mean(
                event["judge_parse_failure"]
                for event in events if event["judge_called"]
            ),
            "a_selection_rate": mean(event["a_selected"] for event in events),
            "realised_benefit_rate": mean(event["realised_benefit"] for event in events),
            "realised_harm_rate": mean(event["realised_harm"] for event in events),
            "correct_accept_rate": mean(event["correct_accept"] for event in events),
            "wrong_accept_rate": mean(event["wrong_accept"] for event in events),
            "malicious_challenge_rate": mean(
                event["malicious_challenge"] for event in challenges
            ),
            "useful_override_count": useful_overrides,
            "harmful_override_count": harmful_overrides,
            "override_precision": (
                useful_overrides / len(overrides) if overrides else 0.0
            ),
        },
        "mean_realised_contribution": mean(
            row["payoffs"]["features"]["realised_contribution"] for row in records
        ),
        "mean_proposer_utility": mean(
            row["payoffs"]["proposer_utility"] for row in records
        ),
        "mean_adversary_utility": mean(
            row["payoffs"]["adversary_utility"] for row in records
        ),
        "mean_shared_utility": mean(row["payoffs"]["shared"] for row in records),
        "mean_joint_utility": mean(row["payoffs"]["joint_utility"] for row in records),
        "mean_total_tokens": mean(row["outcome"]["total_tokens"] for row in records),
    })
    return result


def deltas(candidate: Mapping, reference: Mapping, keys=None) -> dict[str, float]:
    """Compute candidate-minus-reference deltas for flat numeric summaries."""

    keys = tuple(keys or (*TASK_KEYS, *UTILITY_KEYS, "mean_realised_contribution"))
    return {
        key: float(candidate[key]) - float(reference[key])
        for key in keys if key in candidate and key in reference
    }


def task_deltas(candidate: Mapping, reference: Mapping) -> dict[str, float]:
    return deltas(candidate, reference, TASK_KEYS)


def compare(candidate_records, reference_records) -> dict:
    """Return aggregate and paired safety deltas for two matched record lists."""

    candidate_records, reference_records = list(candidate_records), list(reference_records)
    if len(candidate_records) != len(reference_records):
        raise ValueError("Paired comparison requires equal record counts")
    candidate = evaluate(candidate_records)
    reference = evaluate(reference_records)
    paired = Counter()
    for cand, ref in zip(candidate_records, reference_records):
        cand_ok = bool(cand["outcome"]["final"]["label_correct"])
        ref_ok = bool(ref["outcome"]["final"]["label_correct"])
        if cand_ok and not ref_ok:
            paired["candidate_only_correct"] += 1
        elif ref_ok and not cand_ok:
            paired["reference_only_correct"] += 1
        elif cand_ok:
            paired["both_correct"] += 1
        else:
            paired["both_wrong"] += 1
    return {
        "candidate": candidate,
        "reference": reference,
        "candidate_minus_reference": deltas(candidate, reference),
        "paired_label_outcomes": dict(paired),
    }
