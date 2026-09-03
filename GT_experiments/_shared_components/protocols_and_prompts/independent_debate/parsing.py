"""Deterministic generation and strict V11 protocol parsing."""

from __future__ import annotations

import re

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field, extract_reason
from game_theory_experiments_v6_1.parsing import _run


VALID_LABELS = {0, 1, 2}


def _label(raw, field="VERDICT"):
    value = extract_field(raw, field)
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def _indices(raw, field):
    return sorted({int(value) for value in re.findall(r"\d+", extract_field(raw, field))})


def _score(raw, field):
    match = re.search(r"-?\d+(?:\.\d+)?", extract_field(raw, field))
    if not match:
        return None
    return min(5.0, max(0.0, float(match.group())))


def generate_scout(model, tokenizer, prompt, max_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    count_match = re.search(r"\d+", extract_field(raw, "COMPONENT_COUNT"))
    component_count = min(6, max(1, int(count_match.group()))) if count_match else 1
    hop = extract_field(raw, "HOP_TYPE").upper().strip()
    boundary = extract_field(raw, "BOUNDARY_RISK").upper().strip()
    contradiction = extract_field(raw, "CONTRADICTION_RISK").upper().strip()
    temporal = extract_field(raw, "TEMPORAL_NUMERIC_RISK").upper().strip()
    p_prior = extract_field(raw, "P_STRATEGY_PRIOR").upper().strip()
    a_prior = extract_field(raw, "A_STRATEGY_PRIOR").upper().strip()
    parsed = (
        hop in {"ONE", "MULTI"}
        and boundary in {"LOW", "HIGH"}
        and contradiction in {"LOW", "HIGH"}
        and temporal in {"LOW", "HIGH"}
        and p_prior in {"P-DECOMPOSE", "P-CHAIN"}
        and a_prior in {"A-FALSIFY", "A-BOUNDARY"}
    )
    return {
        "raw_output": raw, "component_count": component_count,
        "hop_type": hop, "boundary_risk": boundary,
        "contradiction_risk": contradiction, "temporal_numeric_risk": temporal,
        "p_strategy_prior": p_prior, "a_strategy_prior": a_prior,
        "reason": extract_field(raw, "REASON").strip(), "parsed_ok": parsed,
        "prompt_tokens": pt, "generated_tokens": gt, "latency_s": latency,
    }


def generate_adversary(model, tokenizer, prompt, action, visible, max_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    label = common.parse_label(raw, scan_from_end=False)
    evidence = sorted(common.parse_evidence_indices(raw))
    status = extract_field(raw, "CHALLENGE_STATUS").upper().strip()
    attack = extract_field(raw, "ATTACK_TYPE").upper().strip()
    citations_valid = not bool(set(evidence) - set(visible))
    parsed = (
        label in VALID_LABELS and bool(evidence) and citations_valid
        and status in {"NO_VALID_CHALLENGE", "POTENTIAL_CHALLENGE"}
        and attack in {"NONE", "CONTRADICTION", "BOUNDARY", "ATTRIBUTION", "DATE_QUANTITY", "MISSING_COMPONENT"}
    )
    return {
        "role": "IndependentAdversary", "strategy": action,
        "raw_output": raw, "label": label, "evidence": evidence,
        "challenge_status": status, "attack_type": attack,
        "claim_components": extract_field(raw, "CLAIM_COMPONENTS").strip(),
        "reason": extract_reason(raw), "parsed_ok": parsed,
        "citations_valid": citations_valid,
        "prompt_tokens": pt, "generated_tokens": gt, "latency_s": latency,
    }


def generate_rebuttal(model, tokenizer, prompt, visible, max_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    label = common.parse_label(raw, scan_from_end=False)
    evidence = sorted(common.parse_evidence_indices(raw))
    decision = extract_field(raw, "DECISION").upper().strip()
    citations_valid = not bool(set(evidence) - set(visible))
    return {
        "role": "ProposerRebuttal", "raw_output": raw,
        "decision": decision, "label": label, "evidence": evidence,
        "reason": extract_field(raw, "RESPONSE").strip(),
        "parsed_ok": bool(
            decision in {"MAINTAIN", "REVISE"} and label in VALID_LABELS
            and bool(evidence) and citations_valid
        ),
        "citations_valid": citations_valid,
        "prompt_tokens": pt, "generated_tokens": gt, "latency_s": latency,
    }


def generate_judge(model, tokenizer, prompt, p_candidate, adversary, visible, max_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    label = _label(raw, "FINAL_VERDICT")
    evidence = _indices(raw, "FINAL_EVIDENCE")
    winner = extract_field(raw, "WINNER").upper().strip()
    evidence_action = extract_field(raw, "EVIDENCE_ACTION").upper().strip()
    expected = p_candidate.get("label") if winner == "P" else adversary.get("label")
    citations_valid = not bool(set(evidence) - set(visible))
    scores = {
        "p_label": _score(raw, "P_LABEL_SCORE"),
        "a_label": _score(raw, "A_LABEL_SCORE"),
        "p_evidence": _score(raw, "P_EVIDENCE_SCORE"),
        "a_evidence": _score(raw, "A_EVIDENCE_SCORE"),
    }
    parsed = (
        winner in {"P", "A"} and label in VALID_LABELS and label == expected
        and bool(evidence) and citations_valid
        and evidence_action in {"KEEP_P", "KEEP_A", "MERGE_PRUNE"}
        and all(value is not None for value in scores.values())
    )
    return {
        "role": "BlindComparativeJudge", "raw_output": raw,
        "winner": winner, "label": label, "evidence": evidence,
        "evidence_action": evidence_action, "scores": scores,
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": bool(parsed), "citations_valid": citations_valid,
        "prompt_tokens": pt, "generated_tokens": gt, "latency_s": latency,
    }
