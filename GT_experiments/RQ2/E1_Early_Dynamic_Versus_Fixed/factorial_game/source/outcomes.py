"""Materialise final outputs and flexible linear utilities from saved rollouts."""

from __future__ import annotations

from dataclasses import asdict, replace
from math import isnan

from game_theory_experiments_v2.metrics import (
    compute_payoffs,
    fever_correct,
    game_events,
    role_evidence_metrics,
)


def _normalised(tokens, reference):
    return min(1.0, float(tokens) / float(reference)) if reference else 0.0


def compute_separated_payoffs(
    payoff_record,
    blind_judge,
    pair_judge,
    class_weight,
    weights,
    proposer_reference_tokens=260.0,
    adversary_reference_tokens=320.0,
    system_reference_tokens=4000.0,
):
    """Apply linear rewards with distinct P, A, and mechanism token costs.

    P and A are charged only for their own generated reports.  Blind- and
    Pair-Judge prompt/output tokens form a shared mechanism cost.  This stops
    one agent from being charged for another agent's verbosity.
    """

    reward_only = compute_payoffs(
        payoff_record,
        class_weight=class_weight,
        cost_reference_tokens=0.0,
        weights=replace(weights, shared_cost=0.0),
    )
    proposer_cost = _normalised(
        payoff_record["proposer"]["generated_tokens"],
        proposer_reference_tokens,
    )
    adversary_cost = _normalised(
        payoff_record["adversary"]["generated_tokens"],
        adversary_reference_tokens,
    )
    system_tokens = sum(
        int(role["prompt_tokens"]) + int(role["generated_tokens"])
        for role in (blind_judge, pair_judge)
    )
    system_cost = _normalised(system_tokens, system_reference_tokens)
    coefficient = float(weights.shared_cost)

    proposer_role = (
        reward_only["linear"]["proposer_role"] - coefficient * proposer_cost
    )
    adversary_role = (
        reward_only["linear"]["adversary_role"] - coefficient * adversary_cost
    )
    shared = reward_only["linear"]["shared"] - coefficient * system_cost
    total_cost = _normalised(payoff_record["total_tokens"], 4000.0)
    return {
        "weights": asdict(weights),
        "class_weight": class_weight,
        "normalised_token_cost": total_cost,
        "normalised_costs": {
            "proposer_own_output": proposer_cost,
            "adversary_own_output": adversary_cost,
            "shared_judge_system": system_cost,
        },
        "linear": {
            "proposer_reward_before_cost": reward_only["linear"]["proposer_role"],
            "adversary_reward_before_cost": reward_only["linear"]["adversary_role"],
            "shared_reward_before_cost": reward_only["linear"]["shared"],
            "proposer_role": proposer_role,
            "adversary_role": adversary_role,
            "shared": shared,
            "proposer_utility": proposer_role + shared,
            "adversary_utility": adversary_role + shared,
        },
    }


def materialise(record, decision, class_weight, weights):
    gold_sets = [set(value) for value in record["gold_evidence_sets"]]
    final_role = {
        "role": "Final",
        "label": int(decision["label"]),
        "evidence": list(decision["evidence"]),
        "reason": decision["reason"],
        "parsed_ok": True,
        "decision_source": decision["source"],
        "p_score": decision["p_score"],
        "a_score": decision["a_score"],
        "b_score": decision["b_score"],
        "score_margin": decision["score_margin"],
    }
    final_role.update(
        role_evidence_metrics(
            final_role,
            gold_sets,
            record["visible_evidence_indices"],
        )
    )
    proposer = record["proposer"]
    adversary = record["adversary"]
    events = game_events(
        proposer["label"],
        adversary["label"],
        final_role["label"],
        record["true_label"],
        adversary["action"],
        "NO",
    )
    calls = (
        proposer,
        adversary,
        record["blind_judge"],
        record["pair_judge"],
    )
    total_prompt = sum(int(role["prompt_tokens"]) for role in calls)
    total_generated = sum(int(role["generated_tokens"]) for role in calls)
    total_tokens = total_prompt + total_generated
    fever_ok = fever_correct(
        final_role["label"],
        record["true_label"],
        final_role["evidence"],
        gold_sets,
    )
    payoff_record = {
        "proposer": proposer,
        "adversary": adversary,
        "judge": final_role,
        "true_label": record["true_label"],
        "events": events,
        "fever_ok": fever_ok,
        "total_tokens": total_tokens,
    }
    payoffs = compute_separated_payoffs(
        payoff_record,
        record["blind_judge"],
        record["pair_judge"],
        class_weight=class_weight,
        weights=weights,
    )
    if not adversary.get("protocol_valid", False):
        payoffs["linear"]["adversary_role"] -= 0.50
        payoffs["linear"]["adversary_utility"] -= 0.50
    return {
        "decision": decision,
        "final": final_role,
        "events": events,
        "fever_ok": bool(fever_ok),
        "total_prompt_tokens": total_prompt,
        "total_generated_tokens": total_generated,
        "total_tokens": total_tokens,
        "latency_s": sum(float(role["latency_s"]) for role in calls),
        "payoffs": payoffs,
    }
