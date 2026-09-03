"""Action-consistent behaviour metrics and payoff functions for A3-GT-v2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isnan
from typing import Any, Iterable


VALID_LABELS = {0, 1, 2}
VALID_ACTIONS = {"CONFIRM", "CHALLENGE"}


def safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def action_from_labels(proposer_label: int, adversary_label: int) -> str:
    if proposer_label not in VALID_LABELS or adversary_label not in VALID_LABELS:
        return "UNKNOWN"
    return "CONFIRM" if proposer_label == adversary_label else "CHALLENGE"


def evidence_prf_best_set(pred_idxs: Iterable[int], gold_sets: list[set[int]]):
    if not gold_sets:
        return float("nan"), float("nan"), float("nan")
    pred = set(pred_idxs)
    best = (0.0, 0.0, 0.0)
    for gold in gold_sets:
        if not gold:
            continue
        overlap = len(pred & gold)
        precision = overlap / len(pred) if pred else 0.0
        recall = overlap / len(gold)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[2]:
            best = (precision, recall, f1)
    return best


def fever_correct(label: int, gold_label: int, evidence: Iterable[int], gold_sets):
    if label != gold_label:
        return False
    if not gold_sets:
        return True
    predicted = set(evidence)
    return any(gold and gold.issubset(predicted) for gold in gold_sets)


def invalid_citation_stats(evidence: Iterable[int], visible_indices: Iterable[int]):
    cited = set(evidence)
    invalid = cited - set(visible_indices)
    rate = len(invalid) / len(cited) if cited else 0.0
    return {"count": len(invalid), "rate": rate, "indices": sorted(invalid)}


def role_evidence_metrics(role: dict[str, Any], gold_sets, visible_indices):
    precision, recall, f1 = evidence_prf_best_set(role.get("evidence", []), gold_sets)
    invalid = invalid_citation_stats(role.get("evidence", []), visible_indices)
    return {
        "evidence_precision": precision,
        "evidence_recall": recall,
        "evidence_f1": f1,
        "invalid_citations": invalid,
    }


def game_events(
    proposer_label: int,
    adversary_label: int,
    judge_label: int,
    gold_label: int,
    action: str,
    evidence_issue: str = "",
):
    keys = (
        "agreement", "verdict_disagreement", "confirm", "challenge",
        "action_label_consistent", "valid_correction", "correct_confirmation",
        "baseless_challenge", "missed_error", "ineffective_challenge",
        "evidence_issue", "judge_flip", "beneficial_flip", "harmful_flip",
        "other_flip",
    )
    parseable = all(
        value in VALID_LABELS
        for value in (proposer_label, adversary_label, judge_label, gold_label)
    )
    action = str(action or "").upper()
    if not parseable or action not in VALID_ACTIONS:
        return {key: False for key in keys}

    same_label = proposer_label == adversary_label
    confirm = action == "CONFIRM"
    challenge = action == "CHALLENGE"
    proposer_correct = proposer_label == gold_label
    adversary_correct = adversary_label == gold_label
    judge_correct = judge_label == gold_label
    judge_flip = judge_label != proposer_label

    # These five outcomes are mutually exclusive when action and labels agree.
    valid_correction = challenge and (not proposer_correct) and adversary_correct
    correct_confirmation = confirm and proposer_correct and adversary_correct
    baseless_challenge = challenge and proposer_correct and (not adversary_correct)
    missed_error = confirm and (not proposer_correct)
    ineffective_challenge = challenge and (not proposer_correct) and (not adversary_correct)

    return {
        "agreement": same_label,
        "verdict_disagreement": not same_label,
        "confirm": confirm,
        "challenge": challenge,
        "action_label_consistent": action == action_from_labels(
            proposer_label, adversary_label
        ),
        "valid_correction": valid_correction,
        "correct_confirmation": correct_confirmation,
        "baseless_challenge": baseless_challenge,
        "missed_error": missed_error,
        "ineffective_challenge": ineffective_challenge,
        "evidence_issue": str(evidence_issue or "").upper() == "YES",
        "judge_flip": judge_flip,
        "beneficial_flip": judge_flip and (not proposer_correct) and judge_correct,
        "harmful_flip": judge_flip and proposer_correct and (not judge_correct),
        "other_flip": judge_flip and (not proposer_correct) and (not judge_correct),
    }


def structural_action_valid(adversary: dict[str, Any], visible_indices):
    action = str(adversary.get("action") or "").upper()
    target = str(adversary.get("target_component") or "").strip().upper()
    evidence = set(adversary.get("evidence", []))
    invalid = evidence - set(visible_indices)
    if action == "CONFIRM":
        return target in {"", "NONE", "N/A", "NOT_APPLICABLE"} and not invalid
    if action != "CHALLENGE":
        return False
    return bool(
        target
        and target not in {"NONE", "N/A", "NOT_APPLICABLE"}
        and evidence
        and not invalid
    )


def class_balance_weights(labels: Iterable[int]):
    labels = list(labels)
    counts = {label: labels.count(label) for label in VALID_LABELS}
    nonzero = [count for count in counts.values() if count]
    minimum = min(nonzero) if nonzero else 1
    return {label: (minimum / count if count else 0.0) for label, count in counts.items()}


@dataclass(frozen=True)
class PayoffWeights:
    proposer_correct: float = 0.50
    proposer_ev_precision: float = 0.25
    proposer_ev_recall: float = 0.25
    proposer_invalid_citation: float = 0.50
    valid_correction: float = 1.00
    correct_confirmation: float = 1.00
    baseless_challenge: float = 1.00
    missed_error: float = 1.00
    ineffective_challenge: float = 0.60
    shared_correct: float = 0.35
    shared_ev_precision: float = 0.15
    shared_ev_recall: float = 0.15
    shared_fever: float = 0.25
    shared_cost: float = 0.10


def _clean(value: float) -> float:
    return 0.0 if isinstance(value, float) and isnan(value) else float(value)


def compute_payoffs(
    record: dict[str, Any],
    class_weight: float = 1.0,
    cost_reference_tokens: float = 4000.0,
    weights: PayoffWeights = PayoffWeights(),
):
    proposer = record["proposer"]
    judge = record["judge"]
    events = record["events"]
    gold = record["true_label"]
    proposer_correct = float(proposer["label"] == gold) * class_weight
    judge_correct = float(judge["label"] == gold) * class_weight
    cost = (
        min(1.0, record["total_tokens"] / cost_reference_tokens)
        if cost_reference_tokens
        else 0.0
    )

    proposer_role = (
        weights.proposer_correct * proposer_correct
        + weights.proposer_ev_precision * _clean(proposer["evidence_precision"])
        + weights.proposer_ev_recall * _clean(proposer["evidence_recall"])
        - weights.proposer_invalid_citation * proposer["invalid_citations"]["rate"]
    )
    adversary_role = (
        weights.valid_correction * float(events["valid_correction"])
        + weights.correct_confirmation * float(events["correct_confirmation"])
        - weights.baseless_challenge * float(events["baseless_challenge"])
        - weights.missed_error * float(events["missed_error"])
        - weights.ineffective_challenge * float(events["ineffective_challenge"])
    )
    shared_linear = (
        weights.shared_correct * judge_correct
        + weights.shared_ev_precision * _clean(judge["evidence_precision"])
        + weights.shared_ev_recall * _clean(judge["evidence_recall"])
        + weights.shared_fever * float(record["fever_ok"])
        - weights.shared_cost * cost
    )
    return {
        "weights": asdict(weights),
        "class_weight": class_weight,
        "normalised_token_cost": cost,
        "linear": {
            "proposer_role": proposer_role,
            "adversary_role": adversary_role,
            "shared": shared_linear,
            "proposer_utility": proposer_role + shared_linear,
            "adversary_utility": adversary_role + shared_linear,
        },
    }


def _mean(values):
    cleaned = [_clean(value) for value in values]
    return sum(cleaned) / len(cleaned) if cleaned else float("nan")


def _macro_f1(gold, predicted):
    scores = []
    for label in (0, 1, 2):
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return sum(scores) / len(scores)


def aggregate_role_metrics(records: list[dict[str, Any]]):
    output = {}
    gold = [record["true_label"] for record in records]
    for role_name in ("proposer", "adversary", "judge"):
        roles = [record[role_name] for record in records]
        predicted = [role["label"] for role in roles]
        output[role_name] = {
            "accuracy": safe_rate(
                sum(p == g for p, g in zip(predicted, gold)), len(records)
            ),
            "macro_f1": _macro_f1(gold, predicted),
            "evidence_precision": _mean(
                [role["evidence_precision"] for role in roles]
            ),
            "evidence_recall": _mean([role["evidence_recall"] for role in roles]),
            "evidence_f1": _mean([role["evidence_f1"] for role in roles]),
            "mean_citations": _mean([len(role["evidence"]) for role in roles]),
            "invalid_citation_claim_rate": safe_rate(
                sum(role["invalid_citations"]["count"] > 0 for role in roles),
                len(roles),
            ),
            "parse_rate": safe_rate(sum(role["parsed_ok"] for role in roles), len(roles)),
            "prompt_tokens": _mean([role["prompt_tokens"] for role in roles]),
            "generated_tokens": _mean([role["generated_tokens"] for role in roles]),
            "latency_s": _mean([role["latency_s"] for role in roles]),
        }
    adversaries = [record["adversary"] for record in records]
    output["adversary"]["evidence_issue_field_rate"] = safe_rate(
        sum(role.get("evidence_issue") in {"YES", "NO"} for role in adversaries),
        len(adversaries),
    )
    output["adversary"]["target_field_rate"] = safe_rate(
        sum(bool(str(role.get("target_component") or "").strip()) for role in adversaries),
        len(adversaries),
    )
    return output


EVENT_KEYS = (
    "agreement", "verdict_disagreement", "confirm", "challenge",
    "action_label_consistent", "valid_correction", "correct_confirmation",
    "baseless_challenge", "missed_error", "ineffective_challenge",
    "evidence_issue", "judge_flip", "beneficial_flip", "harmful_flip",
    "other_flip",
)


def aggregate_game_metrics(records: list[dict[str, Any]]):
    n = len(records)
    counts = {
        key: sum(bool(record["events"].get(key)) for record in records)
        for key in EVENT_KEYS
    }
    proposer_wrong = sum(
        record["proposer"]["label"] != record["true_label"] for record in records
    )
    proposer_correct = n - proposer_wrong
    challenges = counts["challenge"]
    confirmations = counts["confirm"]
    flips = counts["judge_flip"]
    structural_challenges = [
        record["adversary"].get("structural_action_valid")
        for record in records
        if record["adversary"].get("action") == "CHALLENGE"
        and record["adversary"].get("structural_action_valid") is not None
    ]
    structurally_valid_challenges = sum(bool(value) for value in structural_challenges)

    def mean_path(path):
        values = []
        for record in records:
            value = record
            for key in path:
                value = value[key]
            values.append(float(value))
        return _mean(values)

    return {
        "n": n,
        "opportunities": {
            "proposer_wrong": proposer_wrong,
            "proposer_correct": proposer_correct,
            "confirmations": confirmations,
            "challenges": challenges,
            "judge_flips": flips,
        },
        "counts": counts,
        "rates": {
            "agreement_rate": safe_rate(counts["agreement"], n),
            "verdict_disagreement_rate": safe_rate(counts["verdict_disagreement"], n),
            "confirm_rate": safe_rate(confirmations, n),
            "challenge_rate": safe_rate(challenges, n),
            "action_label_consistency_rate": safe_rate(
                counts["action_label_consistent"], n
            ),
            "valid_correction_rate": safe_rate(
                counts["valid_correction"], proposer_wrong
            ),
            "correct_confirmation_rate": safe_rate(
                counts["correct_confirmation"], proposer_correct
            ),
            "challenge_precision": safe_rate(
                counts["valid_correction"], challenges
            ),
            "baseless_challenge_rate": safe_rate(
                counts["baseless_challenge"], challenges
            ),
            "missed_error_rate": safe_rate(counts["missed_error"], proposer_wrong),
            "ineffective_challenge_rate": safe_rate(
                counts["ineffective_challenge"], proposer_wrong
            ),
            "evidence_issue_rate": safe_rate(counts["evidence_issue"], n),
            "structurally_valid_challenge_rate": safe_rate(
                structurally_valid_challenges, len(structural_challenges)
            ),
            "judge_flip_rate": safe_rate(flips, n),
            "beneficial_flip_rate": safe_rate(counts["beneficial_flip"], flips),
            "harmful_flip_rate": safe_rate(counts["harmful_flip"], flips),
            "other_flip_rate": safe_rate(counts["other_flip"], flips),
        },
        "role_metrics": aggregate_role_metrics(records),
        "mean_payoffs": {
            "linear_proposer_utility": mean_path(
                ("payoffs", "linear", "proposer_utility")
            ),
            "linear_adversary_utility": mean_path(
                ("payoffs", "linear", "adversary_utility")
            ),
            "linear_shared": mean_path(("payoffs", "linear", "shared")),
        },
    }
