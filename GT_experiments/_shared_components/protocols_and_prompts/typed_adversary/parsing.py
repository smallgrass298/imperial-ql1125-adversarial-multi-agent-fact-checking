"""Strict parser for typed A certificates with one retry and safe fallback."""

from __future__ import annotations

import re

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field
from game_theory_experiments_v6_1.parsing import _run

from .prompts import retry_prompt


FACT_ERRORS = {"CONTRADICTION", "ATTRIBUTION", "DATE_QUANTITY"}
BOUNDARY_ERRORS = {"BOUNDARY", "MISSING_COMPONENT"}
ERROR_ALIASES = {
    "NONE": "NONE", "NO_ERROR": "NONE", "N/A": "NONE", "NA": "NONE",
    "CONTRADICTION": "CONTRADICTION", "FALSE_CLAIM": "CONTRADICTION",
    "ATTRIBUTION": "ATTRIBUTION", "ENTITY": "ATTRIBUTION",
    "DATE_QUANTITY": "DATE_QUANTITY", "DATE": "DATE_QUANTITY",
    "QUANTITY": "DATE_QUANTITY", "TEMPORAL": "DATE_QUANTITY",
    "BOUNDARY": "BOUNDARY", "SCOPE": "BOUNDARY",
    "PARTIAL_TRUTH": "BOUNDARY", "MISSING_COMPONENT": "MISSING_COMPONENT",
    "OMISSION": "MISSING_COMPONENT",
}


def _normalise_error(value):
    key = re.sub(r"[\s-]+", "_", str(value).upper().strip())
    return ERROR_ALIASES.get(key, key)


def _label(raw):
    value = extract_field(raw, "AUDITED_VERDICT")
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def _evidence(raw):
    return sorted({
        int(value) for value in re.findall(
            r"\d+", extract_field(raw, "EVIDENCE_SENTENCES"),
        )
    })


def parse_typed_adversary(raw, action, p_label, visible, pt=0, gt=0, latency=0.0):
    label = _label(raw)
    evidence = _evidence(raw)
    raw_error = extract_field(raw, "LABEL_CHANGING_ERROR_TYPE").upper().strip()
    error = _normalise_error(raw_error)
    target = extract_field(raw, "AUDIT_TARGET").strip()
    ledger = extract_field(raw, "COMPONENT_LEDGER").strip()
    reason = extract_field(raw, "REASON").strip()
    changes_label = label in {0, 1, 2} and label != p_label
    reasons = []
    warnings = []
    if label not in {0, 1, 2}:
        reasons.append("invalid_audited_label")
    if not evidence:
        reasons.append("empty_evidence")
    citations_valid = not bool(set(evidence) - set(visible))
    if not citations_valid:
        reasons.append("citation_outside_pool")
    if not reason:
        reasons.append("empty_reason")
    if not changes_label and error != "NONE":
        warnings.append("same_label_error_ignored")
        error = "NONE"
    if changes_label:
        allowed = FACT_ERRORS if action == "A-FALSIFY" else BOUNDARY_ERRORS
        if error not in allowed:
            reasons.append("label_change_uses_wrong_strategy_error_type")
        if target.upper() in {"", "NONE", "N/A", "NOT_APPLICABLE"}:
            reasons.append("label_change_requires_specific_target")
    if action == "A-FALSIFY":
        if ledger.upper() not in {"NOT_APPLICABLE", "N/A", "NA"}:
            reasons.append("falsify_requires_non_applicable_ledger")
    elif action == "A-BOUNDARY":
        statuses = ("SUPPORTED", "CONTRADICTED", "NOT_ESTABLISHED")
        if not ledger or not any(value in ledger.upper() for value in statuses):
            reasons.append("boundary_requires_component_status_ledger")
    else:
        reasons.append("unknown_a_strategy")
    parsed = not reasons
    response = "CORRECT_P" if changes_label else "CONFIRM_P"
    return {
        "role": "TypedConditionalAdversary",
        "strategy": action,
        "raw_output": raw,
        "response": response,
        "label": label,
        "evidence": evidence,
        "target_component": target,
        "audit_target": target,
        "component_ledger": ledger,
        "error_type": error,
        "raw_label_changing_error_type": raw_error,
        "change_justified": "YES" if changes_label else "NO",
        "challenge_status": "POTENTIAL_CHALLENGE" if changes_label else "NO_VALID_CHALLENGE",
        "attack_type": error,
        "claim_components": ledger if action == "A-BOUNDARY" else target,
        "reason": reason,
        "parsed_ok": parsed,
        "citations_valid": citations_valid,
        "protocol_semantics_ok": parsed,
        "typed_certificate_valid": parsed,
        "protocol_failure_reasons": reasons,
        "protocol_warnings": warnings,
        "response_derived_from_label_relation": True,
        "observed_p_label": p_label,
        "prompt_tokens": pt,
        "generated_tokens": gt,
        "latency_s": latency,
    }


def safe_fallback(value, proposer):
    output = dict(value)
    output.update({
        "role": "TypedAdversaryProtocolFallback",
        "response": "PROTOCOL_FALLBACK",
        "label": proposer.get("label"),
        "evidence": sorted(set(proposer.get("evidence", []))),
        "target_component": "",
        "audit_target": "",
        "component_ledger": "",
        "error_type": "NONE",
        "change_justified": "NO",
        "challenge_status": "NO_VALID_CHALLENGE",
        "attack_type": "NONE",
        "parsed_ok": False,
        "citations_valid": True,
        "protocol_semantics_ok": False,
        "typed_certificate_valid": False,
        "protocol_fallback": True,
    })
    return output


def generate_with_retry(model, tokenizer, prompt, action, proposer, visible, max_tokens, retry_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    first = parse_typed_adversary(
        raw, action, proposer.get("label"), visible, pt, gt, latency,
    )
    if first["parsed_ok"]:
        first.update({"retry_called": False, "attempts": 1})
        return first
    retry = retry_prompt(prompt, raw, first["protocol_failure_reasons"])
    raw2, pt2, gt2, latency2 = _run(model, tokenizer, retry, retry_tokens)
    second = parse_typed_adversary(
        raw2, action, proposer.get("label"), visible,
        pt + pt2, gt + gt2, latency + latency2,
    )
    second.update({
        "retry_called": True,
        "attempts": 2,
        "first_raw_output": raw,
        "first_failure_reasons": first["protocol_failure_reasons"],
    })
    return second if second["parsed_ok"] else safe_fallback(second, proposer)
