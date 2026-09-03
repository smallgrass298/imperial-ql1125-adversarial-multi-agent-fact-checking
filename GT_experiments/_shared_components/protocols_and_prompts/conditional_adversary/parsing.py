"""Strict parser for the P-conditioned A response."""

from __future__ import annotations

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field, extract_reason
from game_theory_experiments_v6_1.parsing import _run


VALID_LABELS = {0, 1, 2}
VALID_ERRORS = {
    "CONTRADICTION", "BOUNDARY", "ATTRIBUTION", "DATE_QUANTITY",
    "MISSING_COMPONENT", "NONE",
}


def parse_conditional_adversary(
    raw,
    action,
    p_label,
    visible,
    prompt_tokens=0,
    generated_tokens=0,
    latency_s=0.0,
):
    label = common.parse_label(raw, scan_from_end=False)
    evidence = sorted(common.parse_evidence_indices(raw))
    response = extract_field(raw, "RESPONSE").upper().strip()
    error = extract_field(raw, "ERROR_TYPE").upper().strip()
    justified = extract_field(raw, "CHANGE_JUSTIFIED").upper().strip()
    citations_valid = not bool(set(evidence) - set(visible))
    confirms = (
        response == "CONFIRM_P" and label == p_label
        and justified == "NO" and error == "NONE"
    )
    corrects = (
        response == "CORRECT_P" and label in VALID_LABELS and label != p_label
        and justified == "YES" and error in VALID_ERRORS - {"NONE"}
    )
    parsed = bool(
        label in VALID_LABELS and evidence and citations_valid
        and response in {"CONFIRM_P", "CORRECT_P"}
        and justified in {"YES", "NO"} and error in VALID_ERRORS
        and (confirms or corrects)
    )
    return {
        "role": "PConditionedAdversary",
        "strategy": action,
        "raw_output": raw,
        "response": response,
        "label": label,
        "evidence": evidence,
        "target_component": extract_field(raw, "TARGET_COMPONENT").strip(),
        "error_type": error,
        "change_justified": justified,
        "challenge_status": "POTENTIAL_CHALLENGE" if corrects else "NO_VALID_CHALLENGE",
        "attack_type": error,
        "claim_components": extract_field(raw, "CLAIM_COMPONENTS").strip(),
        "reason": extract_reason(raw),
        "parsed_ok": parsed,
        "citations_valid": citations_valid,
        "protocol_semantics_ok": confirms or corrects,
        "observed_p_label": p_label,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": latency_s,
    }


def generate_conditional_adversary(
    model,
    tokenizer,
    prompt,
    action,
    p_label,
    visible,
    max_tokens,
):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    return parse_conditional_adversary(
        raw, action, p_label, visible, pt, gt, latency,
    )

