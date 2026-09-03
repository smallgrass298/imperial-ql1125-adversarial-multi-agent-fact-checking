"""Factorised decisions and linear marginal-contribution payoffs."""

from __future__ import annotations

from dataclasses import asdict
from math import isnan

from game_theory_experiments_v2.metrics import fever_correct, role_evidence_metrics

from .config import PAYOFF_WEIGHTS, VALID_LABELS


def _clean(value):
    value = float(value)
    return 0.0 if isnan(value) else value


def resolve_final(record):
    p = record["proposer"]
    a = record["adversary"]
    j = record.get("arbiter")
    if (
        record["a_action"] == "A-ACCEPT"
        or not a.get("protocol_valid")
        or not j
        or not j.get("parsed_ok")
        or not j.get("citations_valid")
    ):
        return {
            "label_source": "P",
            "evidence_source": "P",
            "label": p.get("label", -1),
            "evidence": sorted(set(p.get("evidence", []))),
            "reason": p.get("reason", ""),
            "parsed_ok": p.get("label") in VALID_LABELS,
        }
    label_source = j.get("label_source", "P")
    label = p.get("label", -1) if label_source == "P" else a.get("label", -1)
    if label not in VALID_LABELS:
        label_source, label = "P", p.get("label", -1)
    evidence_source = {
        "KEEP_P": "P",
        "USE_A_EDIT": "A",
        "MERGE_AND_PRUNE": "P+A",
    }.get(j.get("evidence_source"), "P")
    evidence = sorted(set(j.get("evidence", [])))
    if not evidence:
        evidence_source = "P"
        evidence = sorted(set(p.get("evidence", [])))
    return {
        "label_source": label_source,
        "evidence_source": evidence_source,
        "label": label,
        "evidence": evidence,
        "reason": j.get("reason", ""),
        "parsed_ok": label in VALID_LABELS,
    }


def _evidence_complete(evidence, gold_sets):
    chosen = set(evidence)
    return any(set(gold) <= chosen for gold in gold_sets)


def materialise(record, weights=PAYOFF_WEIGHTS):
    output = dict(record)
    gold_sets = [set(values) for values in record["gold_evidence_sets"]]
    visible = record["visible_evidence_indices"]
    p = record["proposer"]
    a = record["adversary"]
    j = record.get("arbiter") or {}
    final = resolve_final(record)
    final.update(role_evidence_metrics(final, gold_sets, visible))
    p_correct = float(p.get("label") == record["true_label"])
    final_correct = float(final["label"] == record["true_label"])
    p_fever = float(fever_correct(p.get("label", -1), record["true_label"], p.get("evidence", []), gold_sets))
    final_fever = float(fever_correct(final["label"], record["true_label"], final["evidence"], gold_sets))
    label_delta = final_correct - p_correct
    evidence_f1_delta = _clean(final["evidence_f1"]) - _clean(p.get("evidence_f1", 0.0))
    fever_delta = final_fever - p_fever
    audited = record["a_action"] != "A-ACCEPT"
    protocol_invalid = audited and not bool(a.get("protocol_valid"))
    total_tokens = sum(
        int(role.get("prompt_tokens", 0)) + int(role.get("generated_tokens", 0))
        for role in (p, a, j)
    )
    cost = min(1.0, total_tokens / 5000.0)
    p_local = (
        weights.p_label_correct * p_correct
        + weights.p_evidence_precision * _clean(p.get("evidence_precision", 0.0))
        + weights.p_evidence_recall * _clean(p.get("evidence_recall", 0.0))
        + weights.p_fever * p_fever
        - weights.p_invalid_citation * float(p.get("invalid_citations", {}).get("rate", 0.0))
        - weights.p_generation_cost * min(1.0, (p.get("prompt_tokens", 0) + p.get("generated_tokens", 0)) / 2500.0)
    )
    # This is the requested actual-contribution reward. It compares the final
    # outcome with the exact same P report before A/J intervention.
    a_local = (
        weights.a_label_delta * label_delta
        + weights.a_evidence_f1_delta * evidence_f1_delta
        + weights.a_fever_delta * fever_delta
        - weights.a_protocol_invalid * float(protocol_invalid)
        - weights.a_audit_cost * float(audited)
    )
    shared = (
        weights.shared_label_correct * final_correct
        + weights.shared_evidence_precision * _clean(final["evidence_precision"])
        + weights.shared_evidence_recall * _clean(final["evidence_recall"])
        + weights.shared_fever * final_fever
        - weights.shared_cost * cost
    )
    events = {
        "audited": audited,
        "protocol_invalid": protocol_invalid,
        "label_changed": final["label"] != p.get("label"),
        "evidence_changed": set(final["evidence"]) != set(p.get("evidence", [])),
        "beneficial_label_change": label_delta > 0,
        "harmful_label_change": label_delta < 0,
        "beneficial_evidence_change": evidence_f1_delta > 1e-9,
        "harmful_evidence_change": evidence_f1_delta < -1e-9,
        "label_delta": label_delta,
        "evidence_f1_delta": evidence_f1_delta,
        "fever_delta": fever_delta,
        "p_label_wrong": not bool(p_correct),
        "p_evidence_incomplete": not _evidence_complete(p.get("evidence", []), gold_sets),
    }
    output["outcome"] = {
        "final": final,
        "fever_ok": bool(final_fever),
        "events": events,
        "total_tokens": total_tokens,
        "normalised_cost": cost,
    }
    output["payoffs"] = {
        "weights": asdict(weights),
        "p_local": p_local,
        "a_local": a_local,
        "shared": shared,
        "proposer_utility": p_local + shared,
        "adversary_utility": a_local + shared,
        "a_actual_contribution": {
            "label_delta": label_delta,
            "evidence_f1_delta": evidence_f1_delta,
            "fever_delta": fever_delta,
        },
    }
    return output
