"""Linear mixed-motive payoffs and gold-free final decision materialisation."""

from __future__ import annotations

from dataclasses import asdict
from math import isnan

from game_theory_experiments_v2.metrics import fever_correct, role_evidence_metrics

from .config import PAYOFF_WEIGHTS, VALID_LABELS


def _clean(value):
    value = float(value)
    return 0.0 if isnan(value) else value


def resolve_final(record):
    proposer = record["proposer"]
    adversary = record["adversary"]
    arbiter = record.get("arbiter")
    if record["a_action"] == "A-ACCEPT" or not arbiter:
        source, role = "P", proposer
    else:
        source = arbiter.get("source", "J")
        if source == "P":
            role = proposer
        elif source == "A" and adversary.get("protocol_valid"):
            role = adversary
        else:
            source, role = "J", arbiter
    label = role.get("label", -1)
    evidence = sorted(set(role.get("evidence", [])))
    if label not in VALID_LABELS:
        source, role = "P", proposer
        label = role.get("label", -1)
        evidence = sorted(set(role.get("evidence", [])))
    return {
        "source": source,
        "label": label,
        "evidence": evidence,
        "reason": role.get("reason", ""),
        "parsed_ok": label in VALID_LABELS,
    }


def _events(record, final):
    p = record["proposer"]
    a = record["adversary"]
    gold = record["true_label"]
    audited = record["a_action"] != "A-ACCEPT"
    p_correct = p.get("label") == gold
    a_correct = a.get("label") == gold
    same = p.get("label") == a.get("label")
    decision = a.get("audit_decision")
    gold_sets = [set(values) for values in record["gold_evidence_sets"]]
    p_fever = fever_correct(p.get("label", -1), gold, p.get("evidence", []), gold_sets)
    a_fever = fever_correct(a.get("label", -1), gold, a.get("evidence", []), gold_sets)
    evidence_delta = _clean(a.get("evidence_f1", 0.0)) - _clean(p.get("evidence_f1", 0.0))
    eligible_repair = audited and decision == "REPAIR" and p_correct and a_correct
    helpful_repair = (
        eligible_repair and (evidence_delta > 1e-9 or (a_fever and not p_fever))
    )
    unhelpful_repair = audited and decision == "REPAIR" and not helpful_repair
    valid_correction = audited and decision == "CHALLENGE" and (not p_correct) and a_correct
    baseless = audited and decision == "CHALLENGE" and p_correct and not a_correct
    ineffective = audited and decision == "CHALLENGE" and (not p_correct) and (not a_correct)
    missed = decision == "ACCEPT" and not p_correct
    correct_accept = decision == "ACCEPT" and p_correct
    final_correct = final["label"] == gold
    return {
        "audited": audited,
        "agreement": same,
        "challenge": decision == "CHALLENGE",
        "repair": decision == "REPAIR",
        "accept": decision == "ACCEPT",
        "valid_correction": valid_correction,
        "correct_accept": correct_accept,
        "helpful_repair": helpful_repair,
        "unhelpful_repair": unhelpful_repair,
        "evidence_gain": max(0.0, evidence_delta) if eligible_repair else 0.0,
        "evidence_loss": max(0.0, -evidence_delta) if eligible_repair else 0.0,
        "baseless_challenge": baseless,
        "missed_error": missed,
        "ineffective_challenge": ineffective,
        "protocol_invalid": not bool(a.get("protocol_valid")),
        "beneficial_final_change": final["label"] != p.get("label") and (not p_correct) and final_correct,
        "harmful_final_change": final["label"] != p.get("label") and p_correct and not final_correct,
    }


def materialise(record, weights=PAYOFF_WEIGHTS):
    output = dict(record)
    gold_sets = [set(values) for values in record["gold_evidence_sets"]]
    visible = record["visible_evidence_indices"]
    final = resolve_final(record)
    final.update(role_evidence_metrics(final, gold_sets, visible))
    final_correct = float(final["label"] == record["true_label"])
    final_fever = float(fever_correct(final["label"], record["true_label"], final["evidence"], gold_sets))
    events = _events(record, final)
    p = record["proposer"]
    a = record["adversary"]
    arbiter = record.get("arbiter") or {}
    total_tokens = sum(
        int(role.get("prompt_tokens", 0)) + int(role.get("generated_tokens", 0))
        for role in (p, a, arbiter)
    )
    cost = min(1.0, total_tokens / 5000.0)
    p_fever = float(fever_correct(p.get("label", -1), record["true_label"], p.get("evidence", []), gold_sets))
    p_local = (
        weights.p_label_correct * float(p.get("label") == record["true_label"])
        + weights.p_evidence_precision * _clean(p.get("evidence_precision", 0.0))
        + weights.p_evidence_recall * _clean(p.get("evidence_recall", 0.0))
        + weights.p_fever * p_fever
        - weights.p_invalid_citation * float(p.get("invalid_citations", {}).get("rate", 0.0))
        - weights.p_generation_cost * min(1.0, (p.get("prompt_tokens", 0) + p.get("generated_tokens", 0)) / 2500.0)
    )
    a_local = (
        weights.a_valid_correction * float(events["valid_correction"])
        + weights.a_correct_accept * float(events["correct_accept"])
        + weights.a_helpful_repair * float(events["helpful_repair"])
        + weights.a_evidence_gain * float(events["evidence_gain"])
        - weights.a_evidence_loss * float(events["evidence_loss"])
        - weights.a_unhelpful_repair * float(events["unhelpful_repair"])
        - weights.a_baseless_challenge * float(events["baseless_challenge"])
        - weights.a_missed_error * float(events["missed_error"])
        - weights.a_ineffective_challenge * float(events["ineffective_challenge"])
        - weights.a_protocol_invalid * float(events["protocol_invalid"])
        - weights.a_audit_cost * float(events["audited"])
    )
    shared = (
        weights.shared_label_correct * final_correct
        + weights.shared_evidence_precision * _clean(final["evidence_precision"])
        + weights.shared_evidence_recall * _clean(final["evidence_recall"])
        + weights.shared_fever * final_fever
        - weights.shared_cost * cost
    )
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
    }
    return output
