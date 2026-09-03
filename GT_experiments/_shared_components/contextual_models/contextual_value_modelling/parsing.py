"""Strict V7 parsers and the zero-call ACCEPT action."""

from __future__ import annotations

import re

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field, extract_reason
from game_theory_experiments_v6_1.parsing import _run

from .config import VALID_LABELS


def _indices(raw, field):
    return sorted({int(value) for value in re.findall(r"\d+", extract_field(raw, field))})


def _label(raw, field):
    value = extract_field(raw, field)
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def generate_proposer(model, tokenizer, prompt, action, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    label = common.parse_label(raw, scan_from_end=False)
    return {
        "role": "Proposer",
        "strategy": action,
        "raw_output": raw,
        "label": label,
        "evidence": sorted(common.parse_evidence_indices(raw)),
        "claim_components": extract_field(raw, "CLAIM_COMPONENTS").strip(),
        "evidence_links": extract_field(raw, "EVIDENCE_LINKS").strip(),
        "reason": extract_reason(raw),
        "parsed_ok": label in VALID_LABELS,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": latency,
    }


def generate_adversary(model, tokenizer, prompt, action, proposer, visible_indices, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    proposed_label = _label(raw, "PROPOSED_VERDICT")
    label_decision = extract_field(raw, "LABEL_DECISION").upper().strip()
    evidence_decision = extract_field(raw, "EVIDENCE_DECISION").upper().strip()
    audit_evidence = _indices(raw, "AUDIT_EVIDENCE")
    add = _indices(raw, "ADD_EVIDENCE")
    remove = _indices(raw, "REMOVE_EVIDENCE")
    p_evidence = set(proposer.get("evidence", []))
    edited = sorted((p_evidence - set(remove)) | set(add))
    visible = set(visible_indices)
    citations = set(audit_evidence) | set(add) | set(remove)
    base_valid = (
        proposed_label in VALID_LABELS
        and label_decision in {"KEEP", "CHANGE"}
        and evidence_decision in {"KEEP", "EDIT"}
        and not (citations - visible)
    )
    if action == "A-LABEL":
        action_valid = (
            (label_decision == "CHANGE" and proposed_label != proposer.get("label") and bool(audit_evidence))
            or (label_decision == "KEEP" and proposed_label == proposer.get("label") and evidence_decision == "KEEP")
        )
        candidate_evidence = audit_evidence if label_decision == "CHANGE" else list(proposer.get("evidence", []))
    elif action == "A-EVIDENCE":
        action_valid = (
            label_decision == "KEEP"
            and proposed_label == proposer.get("label")
            and (
                (evidence_decision == "EDIT" and edited != sorted(p_evidence) and bool(add or remove))
                or (evidence_decision == "KEEP" and not add and not remove)
            )
        )
        candidate_evidence = edited if evidence_decision == "EDIT" else sorted(p_evidence)
    else:
        raise KeyError(action)
    return {
        "role": "Adversary",
        "strategy": action,
        "raw_output": raw,
        "label_decision": label_decision or "UNKNOWN",
        "evidence_decision": evidence_decision or "UNKNOWN",
        "label": proposed_label,
        "evidence": sorted(candidate_evidence),
        "audit_evidence": audit_evidence,
        "add_evidence": add,
        "remove_evidence": remove,
        "error_type": extract_field(raw, "ERROR_TYPE").upper().strip(),
        "target_component": extract_field(raw, "TARGET_COMPONENT").strip(),
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": proposed_label in VALID_LABELS,
        "protocol_valid": bool(base_valid and action_valid),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": latency,
    }


def synthetic_accept(proposer):
    return {
        "role": "Adversary",
        "strategy": "A-ACCEPT",
        "raw_output": "",
        "label_decision": "KEEP",
        "evidence_decision": "KEEP",
        "label": proposer.get("label", -1),
        "evidence": list(proposer.get("evidence", [])),
        "audit_evidence": [],
        "add_evidence": [],
        "remove_evidence": [],
        "error_type": "NONE",
        "target_component": "NONE",
        "reason": "Zero-call acceptance of the Proposer report.",
        "parsed_ok": proposer.get("label") in VALID_LABELS,
        "protocol_valid": proposer.get("label") in VALID_LABELS,
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "latency_s": 0.0,
    }


def generate_arbiter(model, tokenizer, prompt, proposer, adversary, visible_indices, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    label = _label(raw, "FINAL_VERDICT")
    evidence = _indices(raw, "FINAL_EVIDENCE")
    label_source = extract_field(raw, "LABEL_SOURCE").upper().strip()
    evidence_action = extract_field(raw, "EVIDENCE_ACTION").upper().strip()
    expected_label = proposer.get("label") if label_source == "P" else adversary.get("label")
    strategy = adversary.get("strategy")
    factorised_source_valid = not (
        strategy == "A-EVIDENCE" and label_source != "P"
    )
    parsed = (
        label in VALID_LABELS
        and label_source in {"P", "A"}
        and evidence_action in {"KEEP_P", "USE_A_EDIT", "MERGE_AND_PRUNE"}
        and label == expected_label
        and factorised_source_valid
    )
    return {
        "role": "FactorisedArbiter",
        "raw_output": raw,
        "p_label_valid": extract_field(raw, "P_LABEL_VALID").upper().strip(),
        "a_label_change_valid": extract_field(raw, "A_LABEL_CHANGE_VALID").upper().strip(),
        "label_source": label_source or "UNKNOWN",
        "evidence_source": evidence_action or "UNKNOWN",
        "label": label,
        "evidence": evidence,
        "evidence_complete_claim": extract_field(raw, "EVIDENCE_COMPLETE").upper().strip(),
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": bool(parsed),
        "citations_valid": not bool(set(evidence) - set(visible_indices)),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": latency,
    }
