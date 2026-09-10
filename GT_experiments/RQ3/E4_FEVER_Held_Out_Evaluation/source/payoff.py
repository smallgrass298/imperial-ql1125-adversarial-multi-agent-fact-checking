from __future__ import annotations

import copy
from typing import Any, Mapping

from .metrics import evidence_prf_best_set, fever_correct

from .config import JUDGE_MARGIN, PAYOFFS, LinearPayoffWeights


VALID_LABELS = {0, 1}


def _clean(value: float) -> float:
    value = float(value)
    return 0.0 if value != value else value


def report_metrics(report: Mapping[str, Any], gold: Mapping[str, Any]) -> dict[str, Any]:
    label = int(report.get("label", -1))
    evidence = sorted({int(value) for value in report.get("evidence", [])})
    true_label = int(gold["true_label"])
    gold_sets = [set(int(value) for value in values) for values in gold["gold_evidence_sets"]]
    precision, recall, f1 = evidence_prf_best_set(evidence, gold_sets)
    return {
        "label": label,
        "evidence": evidence,
        "label_correct": bool(label == true_label),
        "evidence_precision": _clean(precision),
        "evidence_recall": _clean(recall),
        "evidence_f1": _clean(f1),
        "fever_ok": bool(fever_correct(label, true_label, evidence, gold_sets)),
    }


def resolve_public(cell: Mapping[str, Any], margin: float = JUDGE_MARGIN) -> dict[str, Any]:
    """Resolve one cell without consulting gold or any offline target."""

    p = cell["proposer"]
    a = cell["adversary"]
    strategy = str(cell["a_action"])
    judge = cell.get("judge")
    active = strategy != "A-ACCEPT" and str(a.get("action")) != "NO_CHANGE"
    valid_a = bool(active and a.get("parsed_ok") and a.get("protocol_valid"))
    valid_j = bool(judge and judge.get("parsed_ok"))
    p_score = judge.get("p_linear_score") if valid_j else None
    a_score = judge.get("a_linear_score") if valid_j else None
    a_wins = bool(
        valid_a
        and valid_j
        and judge.get("selected_side") == "A"
        and a_score is not None
        and p_score is not None
        and float(a_score) > float(p_score) + float(margin)
    )
    selected = a if a_wins else p
    return {
        "winner": "A" if a_wins else "P",
        "label": int(selected.get("label", -1)),
        "evidence": sorted({int(value) for value in selected.get("evidence", [])}),
        "label_source": "A" if a_wins else "P",
        "events": {
            "a_active_strategy": strategy != "A-ACCEPT",
            "a_proposed_change": active,
            "a_protocol_valid": bool(a.get("parsed_ok") and a.get("protocol_valid")),
            "judge_called": judge is not None,
            "judge_valid": valid_j,
            "a_selected": a_wins,
        },
        "judge_margin": float(margin),
        "judge_scores": {"P": p_score, "A": a_score},
    }


def direct_a_public(cell: Mapping[str, Any]) -> dict[str, Any]:
    """Diagnostic counterfactual: adopt a valid proposed edit without Judge."""

    a = cell["adversary"]
    strategy = str(cell["a_action"])
    proposed = strategy != "A-ACCEPT" and str(a.get("action")) != "NO_CHANGE"
    selected = a if proposed and a.get("parsed_ok") and a.get("protocol_valid") else cell["proposer"]
    return {
        "label": int(selected.get("label", -1)),
        "evidence": sorted({int(value) for value in selected.get("evidence", [])}),
    }


def _tokens(*reports: Mapping[str, Any] | None) -> int:
    return sum(
        int(report.get("prompt_tokens", 0)) + int(report.get("generated_tokens", 0))
        for report in reports if report
    )


def task_value(metrics: Mapping[str, Any], weights: LinearPayoffWeights = PAYOFFS) -> float:
    return (
        weights.task_label_correct * float(metrics["label_correct"])
        + weights.task_evidence_f1 * float(metrics["evidence_f1"])
        + weights.task_fever * float(metrics["fever_ok"])
    )


def materialise(cell: Mapping[str, Any], weights: LinearPayoffWeights = PAYOFFS) -> dict[str, Any]:
    """Freeze the public outcome first, then attach gold and linear utilities."""

    value = copy.deepcopy(dict(cell))
    targets = value.get("offline_targets")
    if not isinstance(targets, Mapping):
        raise ValueError("cell lacks separately attached offline_targets")
    public = resolve_public(value)
    p_metrics = report_metrics(value["proposer"], targets)
    a_metrics = report_metrics(value["adversary"], targets)
    final_metrics = report_metrics(public, targets)
    direct_metrics = report_metrics(direct_a_public(value), targets)
    p_value = task_value(p_metrics, weights)
    final_value = task_value(final_metrics, weights)
    direct_value = task_value(direct_metrics, weights)
    contribution = final_value - p_value
    direct_contribution = direct_value - p_value
    harmful = contribution < -1.0e-12
    beneficial = contribution > 1.0e-12
    active = str(value["a_action"]) != "A-ACCEPT"
    proposed = bool(public["events"]["a_proposed_change"])
    p_tokens = _tokens(value["proposer"])
    a_tokens = _tokens(value.get("adversary"), value.get("judge"))
    total_tokens = p_tokens + a_tokens

    p_utility = (
        weights.p_own_label_correct * float(p_metrics["label_correct"])
        + weights.p_final_task_value * final_value
        - weights.p_correct_overturn_penalty
        * float(p_metrics["label_correct"] and public["winner"] == "A" and not final_metrics["label_correct"])
        - weights.p_token_k_penalty * p_tokens / 1000.0
    )
    if active:
        a_utility = (
            weights.a_realised_contribution * contribution
            + weights.a_final_label_correct * float(final_metrics["label_correct"])
            - weights.a_harm_penalty * float(harmful)
            - weights.a_active_cost
            - weights.a_unproductive_active_penalty * float(not proposed or abs(contribution) <= 1.0e-12)
            - weights.a_token_k_penalty * a_tokens / 1000.0
        )
    else:
        a_utility = (
            weights.a_correct_accept * float(p_metrics["label_correct"])
            - weights.a_wrong_accept_penalty * float(not p_metrics["label_correct"])
        )
    shared = (
        weights.shared_label_correct * float(final_metrics["label_correct"])
        + weights.shared_evidence_f1 * float(final_metrics["evidence_f1"])
        + weights.shared_fever * float(final_metrics["fever_ok"])
        - weights.shared_token_k_penalty * total_tokens / 1000.0
    )
    public["events"].update({
        "realised_benefit": beneficial,
        "realised_harm": harmful,
        "direct_candidate_benefit": direct_contribution > 1.0e-12,
        "direct_candidate_harm": direct_contribution < -1.0e-12,
        "beneficial_candidate_lost_by_judge": direct_contribution > 1.0e-12 and contribution <= 1.0e-12,
        "harmful_candidate_blocked_by_judge": direct_contribution < -1.0e-12 and contribution >= -1.0e-12,
    })
    value.update({
        "phase": "offline_materialised",
        "offline_gold": {
            "true_label": int(targets["true_label"]),
            "gold_evidence_sets": [list(map(int, values)) for values in targets["gold_evidence_sets"]],
        },
        "outcome": {"public": public, "final": final_metrics, "total_tokens": total_tokens},
        "role_metrics": {"proposer": p_metrics, "adversary": a_metrics, "direct_adversary": direct_metrics},
        "payoffs": {
            "proposer_utility": float(p_utility),
            "adversary_utility": float(a_utility),
            "shared_utility": float(shared),
            "joint_utility": float(p_utility + a_utility + shared),
            "features": {
                "p_task_value": float(p_value),
                "final_task_value": float(final_value),
                "direct_a_task_value": float(direct_value),
                "realised_contribution": float(contribution),
                "direct_contribution": float(direct_contribution),
                "active_a_cost": bool(active),
            },
            "weights": weights.to_dict(),
        },
    })
    # Public generation never receives the answer key; retain a single explicit
    # offline copy rather than leaving two target fields around.
    value.pop("offline_targets", None)
    return value


def final_report(row: Mapping[str, Any], source: str = "final") -> Mapping[str, Any]:
    if source == "final":
        return row["outcome"]["final"]
    if source == "proposer":
        return row["role_metrics"]["proposer"]
    if source == "direct_adversary":
        return row["role_metrics"]["direct_adversary"]
    raise ValueError(source)
