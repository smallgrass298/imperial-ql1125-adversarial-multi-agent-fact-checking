"""Materialise V11.6 with a linear realised-contribution reward for A."""

from __future__ import annotations

from dataclasses import asdict

from game_theory_experiments_v11_independent_debate.payoffs import materialise
from game_theory_experiments_v11_3_grounded_disagreement_game.protocol import (
    agreement_judge,
    final_judge,
    resolution,
)

from . import SCHEMA_VERSION
from .config import PAYOFFS


DROP_FIELDS = {
    "schema_version", "rollout_id", "source_rollout_id", "outcome",
    "role_metrics", "payoffs", "judge", "rebuttal", "argument_rebuttal",
    "defense_packet", "challenge_packet", "arbitration_passes",
    "disagreement_resolution", "adversary",
}


def decision_value(metrics, true_label):
    return (
        float(metrics["label"] == int(true_label))
        + 0.15 * float(metrics["evidence_precision"])
        + 0.40 * float(metrics["evidence_recall"])
        + 0.70 * float(metrics["fever_ok"])
    )


def apply_contribution_payoffs(output, weights=PAYOFFS):
    true = int(output["true_label"])
    pm = output["role_metrics"]["proposer"]
    am = output["role_metrics"]["adversary"]
    final = output["outcome"]["final"]
    p_correct = float(pm["label"] == true)
    final_correct = float(final["label"] == true)
    cost = min(1.0, float(output["outcome"]["total_tokens"]) / 6000.0)

    p_value = decision_value(pm, true)
    a_value = decision_value(am, true)
    final_value = decision_value(final, true)
    potential_delta = a_value - p_value
    realised_delta = final_value - p_value
    potential_positive = max(0.0, potential_delta)
    potential_harmful = max(0.0, -potential_delta)
    realised_positive = max(0.0, realised_delta)
    realised_harmful = max(0.0, -realised_delta)

    adversary = output["adversary"]
    correction = adversary.get("response") == "CORRECT_P"
    confirmation = adversary.get("response") == "CONFIRM_P"
    correct_confirmation = float(confirmation and p_correct)
    missed_wrong_p = float(confirmation and not p_correct)
    baseless_correction = float(correction and potential_delta <= 1.0e-12)

    p_local = (
        weights.p_label_correct * p_correct
        + weights.p_evidence_precision * float(pm["evidence_precision"])
        + weights.p_evidence_recall * float(pm["evidence_recall"])
        + weights.p_fever * float(pm["fever_ok"])
        - weights.p_cost * cost
    )
    a_local = (
        weights.a_realised_positive * realised_positive
        - weights.a_realised_harmful * realised_harmful
        + weights.a_potential_positive * potential_positive
        - weights.a_potential_harmful * potential_harmful
        + weights.a_correct_confirmation * correct_confirmation
        - weights.a_missed_wrong_p * missed_wrong_p
        - weights.a_baseless_correction * baseless_correction
        + weights.a_evidence_precision * float(am["evidence_precision"])
        + weights.a_evidence_recall * float(am["evidence_recall"])
        - weights.a_cost * cost
    )
    shared = (
        weights.shared_label_correct * final_correct
        + weights.shared_evidence_precision * float(final["evidence_precision"])
        + weights.shared_evidence_recall * float(final["evidence_recall"])
        + weights.shared_fever * float(final["fever_ok"])
        - weights.shared_cost * cost
    )
    output["payoffs"] = {
        "weights": asdict(weights),
        "features": {
            "p_decision_value": p_value,
            "a_candidate_decision_value": a_value,
            "final_decision_value": final_value,
            "potential_contribution": potential_delta,
            "realised_contribution": realised_delta,
            "potential_positive": potential_positive,
            "potential_harmful": potential_harmful,
            "realised_positive": realised_positive,
            "realised_harmful": realised_harmful,
            "correct_confirmation": correct_confirmation,
            "missed_wrong_p": missed_wrong_p,
            "baseless_correction": baseless_correction,
            "cost": cost,
        },
        "p_local": p_local,
        "a_local": a_local,
        "shared": shared,
        "proposer_utility": p_local + shared,
        "adversary_utility": a_local + shared,
        "joint_utility": (p_local + a_local) / 2.0 + shared,
    }
    output["outcome"]["events"].update({
        "a_conditioned_on_p": True,
        "a_attempted_correction": correction,
        "a_confirmed_p": confirmation,
        "a_potentially_beneficial": potential_positive > 1.0e-12,
        "a_potentially_harmful": potential_harmful > 1.0e-12,
        "a_realised_benefit": realised_positive > 1.0e-12,
        "a_realised_harm": realised_harmful > 1.0e-12,
    })
    return output


def materialise_v116(
    source,
    adversary,
    defense=None,
    passes=None,
    winner=None,
    gate=None,
):
    passes = list(passes or [])
    proposer = source["proposer"]
    disagree = proposer.get("label") != adversary.get("label")
    challenge = adversary if disagree else None
    if disagree:
        decision = resolution(defense or {}, challenge or {}, passes)
        selected = winner or decision["consensus_candidate"]
        judge = final_judge(
            proposer, adversary, defense or {}, challenge or {}, passes,
            selected, gate=gate,
        )
    else:
        decision = {
            "arbiter_called": False,
            "consensus_candidate": "P",
            "passes_parsed": True,
            "order_consistent": True,
        }
        judge = agreement_judge(proposer)

    record = {key: value for key, value in source.items() if key not in DROP_FIELDS}
    rollout_id = (
        f"v11.6:{source.get('split', 'unknown')}:{int(source['index'])}:"
        f"{source['p_action']}:{adversary['strategy']}"
    )
    record.update({
        "schema_version": SCHEMA_VERSION,
        "rollout_id": rollout_id,
        "source_rollout_id": source.get("rollout_id"),
        "a_action": adversary["strategy"],
        "adversary": adversary,
        "rebuttal": None,
        "defense_packet": defense,
        "challenge_packet": challenge,
        "arbitration_passes": passes,
        "disagreement_resolution": decision,
        "judge": judge,
    })
    output = materialise(record)
    output["schema_version"] = SCHEMA_VERSION
    output["outcome"]["events"].update({
        "original_label_disagreement": disagree,
        "arbiter_called": bool(decision.get("arbiter_called")),
        "order_balanced_arbitration": bool(disagree),
        "old_independent_a_removed": True,
        "old_rebuttal_and_judge_removed": True,
    })
    return apply_contribution_payoffs(output)

