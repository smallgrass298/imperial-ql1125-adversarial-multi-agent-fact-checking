"""Deterministic factorised decision and linear actual-contribution payoff."""

from __future__ import annotations

from dataclasses import asdict
from math import isnan

from game_theory_experiments_v2.metrics import fever_correct, role_evidence_metrics

from .config import PAYOFF_WEIGHTS, VALID_LABELS
from .parsing import apply_edit


def _clean(value):
    value = float(value)
    return 0.0 if isnan(value) else value


def materialise(record, weights=PAYOFF_WEIGHTS):
    output = dict(record)
    p = record["proposer"]
    a = record["adversary"]
    j = record.get("arbiter")
    gold_sets = [set(values) for values in record["gold_evidence_sets"]]
    visible = record["visible_evidence_indices"]
    label, evidence, source = apply_edit(p, a, j)
    final = {
        "label": label, "evidence": evidence, "label_source": "A" if source == "A-LABEL" else "P",
        "evidence_source": source if source in {"A-COMPLETE", "A-PRUNE"} else "P",
        "reason": (j or {}).get("reason", p.get("reason", "")),
        "parsed_ok": label in VALID_LABELS,
    }
    final.update(role_evidence_metrics(final, gold_sets, visible))
    p_correct = float(p.get("label") == record["true_label"])
    final_correct = float(label == record["true_label"])
    p_fever = float(fever_correct(p.get("label", -1), record["true_label"], p.get("evidence", []), gold_sets))
    final_fever = float(fever_correct(label, record["true_label"], evidence, gold_sets))
    deltas = {
        "label": final_correct - p_correct,
        "evidence_precision": _clean(final["evidence_precision"]) - _clean(p.get("evidence_precision", 0.0)),
        "evidence_recall": _clean(final["evidence_recall"]) - _clean(p.get("evidence_recall", 0.0)),
        "evidence_f1": _clean(final["evidence_f1"]) - _clean(p.get("evidence_f1", 0.0)),
        "fever": final_fever - p_fever,
    }
    audited = record["a_action"] != "A-ACCEPT"
    invalid = audited and not bool(a.get("protocol_valid"))
    proposed = a.get("audit_decision") == "PROPOSE"
    accepted = bool((j or {}).get("accepted"))
    total_tokens = sum(
        int(role.get("prompt_tokens", 0)) + int(role.get("generated_tokens", 0))
        for role in (p, a, j or {})
    )
    cost = min(1.0, total_tokens / 5000.0)
    a_local = (
        weights.label_delta * deltas["label"]
        + weights.evidence_precision_delta * deltas["evidence_precision"]
        + weights.evidence_recall_delta * deltas["evidence_recall"]
        + weights.evidence_f1_delta * deltas["evidence_f1"]
        + weights.fever_delta * deltas["fever"]
        - weights.invalid_protocol * float(invalid)
        - weights.rejected_proposal * float(proposed and not accepted)
        - weights.audit_cost * float(audited)
    )
    shared = (
        weights.shared_label * final_correct
        + weights.shared_precision * _clean(final["evidence_precision"])
        + weights.shared_recall * _clean(final["evidence_recall"])
        + weights.shared_fever * final_fever
        - weights.shared_cost * cost
    )
    p_standalone = (
        p_correct + 0.25 * _clean(p.get("evidence_precision", 0.0))
        + 0.35 * _clean(p.get("evidence_recall", 0.0)) + 0.70 * p_fever
    )
    output["outcome"] = {
        "final": final, "fever_ok": bool(final_fever), "normalised_cost": cost,
        "total_tokens": total_tokens,
        "events": {
            "audited": audited, "proposed": proposed, "accepted": accepted,
            "protocol_invalid": invalid, "source": source,
            "beneficial": a_local > 1e-9, "harmful": a_local < -1e-9,
            **{f"{key}_delta": value for key, value in deltas.items()},
        },
    }
    output["payoffs"] = {
        "weights": asdict(weights), "p_local": p_standalone,
        "a_local": a_local, "shared": shared,
        "proposer_utility": p_standalone + shared,
        "adversary_utility": a_local + shared,
        "a_actual_contribution": deltas,
    }
    return output

