"""Gold-based offline utilities for training and evaluation only."""

from __future__ import annotations

from math import isnan

from game_theory_experiments_v2.metrics import (
    compute_payoffs,
    fever_correct,
    game_events,
    role_evidence_metrics,
)

from .config import V4_PAYOFF_WEIGHTS


def clean(value):
    return 0.0 if isinstance(value, float) and isnan(value) else float(value)


def gold_report_quality(role, true_label, gold_sets):
    """Target used to calibrate the inference-time linear report scorer."""
    gold_sets = [set(value) for value in gold_sets]
    correct = float(role["label"] == true_label)
    precision = clean(role["evidence_precision"])
    recall = clean(role["evidence_recall"])
    joint = float(
        fever_correct(
            role["label"], true_label, role["evidence"], gold_sets
        )
    )
    invalid = float(role["invalid_citations"]["rate"])
    return max(
        0.0,
        min(
            1.0,
            0.50 * correct
            + 0.20 * precision
            + 0.20 * recall
            + 0.10 * joint
            - 0.25 * invalid,
        ),
    )


def materialise_outcome(
    rollout,
    decision,
    class_weight=1.0,
    protocol_penalty=0.50,
    cost_reference_tokens=4000.0,
):
    """Apply a trained Judge decision, then compute gold-based utilities."""
    gold_sets = [set(value) for value in rollout["gold_evidence_sets"]]
    proposer = rollout["proposer"]
    adversary = rollout["adversary"]
    assessment = rollout["judge_assessment"]
    final_role = {
        "role": "Judge",
        "raw_output": assessment["raw_output"],
        "label": decision["label"],
        "evidence": list(decision["evidence"]),
        "reason": decision["reason"],
        "parsed_ok": decision["label"] in {0, 1, 2},
        "prompt_tokens": assessment["prompt_tokens"],
        "generated_tokens": assessment["generated_tokens"],
        "latency_s": assessment["latency_s"],
        "decision_source": decision["source"],
        "p_score": decision["p_score"],
        "a_score": decision["a_score"],
        "score_margin": decision["score_margin"],
    }
    final_role.update(
        role_evidence_metrics(
            final_role,
            gold_sets,
            rollout["visible_evidence_indices"],
        )
    )
    events = game_events(
        proposer["label"],
        adversary["label"],
        final_role["label"],
        rollout["true_label"],
        adversary["action"],
        "NO",
    )
    total_prompt = (
        proposer["prompt_tokens"]
        + adversary["prompt_tokens"]
        + assessment["prompt_tokens"]
    )
    total_generated = (
        proposer["generated_tokens"]
        + adversary["generated_tokens"]
        + assessment["generated_tokens"]
    )
    fever_ok = fever_correct(
        final_role["label"],
        rollout["true_label"],
        final_role["evidence"],
        gold_sets,
    )
    record = {
        "proposer": proposer,
        "adversary": adversary,
        "judge": final_role,
        "true_label": rollout["true_label"],
        "events": events,
        "fever_ok": fever_ok,
        "total_tokens": total_prompt + total_generated,
    }
    payoffs = compute_payoffs(
        record,
        class_weight=class_weight,
        cost_reference_tokens=cost_reference_tokens,
        weights=V4_PAYOFF_WEIGHTS,
    )
    if not adversary.get("protocol_valid", False):
        payoffs["linear"]["adversary_role"] -= protocol_penalty
        payoffs["linear"]["adversary_utility"] -= protocol_penalty
    return {
        "events": events,
        "judge": final_role,
        "fever_ok": fever_ok,
        "prompt_tokens": total_prompt,
        "gen_tokens": total_generated,
        "total_tokens": total_prompt + total_generated,
        "latency_s": (
            proposer["latency_s"]
            + adversary["latency_s"]
            + assessment["latency_s"]
        ),
        "payoffs": payoffs,
    }
