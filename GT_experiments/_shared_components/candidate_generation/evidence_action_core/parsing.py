"""Strict V8 audit parsers and deterministic edit application."""

from __future__ import annotations

import re

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field
from game_theory_experiments_v6_1.parsing import _run

from .config import VALID_LABELS


def _indices(raw, field):
    return sorted({int(value) for value in re.findall(r"\d+", extract_field(raw, field))})


def _label(raw):
    value = extract_field(raw, "PROPOSED_VERDICT")
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def synthetic_accept(proposer):
    return {
        "role": "Adversary", "strategy": "A-ACCEPT", "raw_output": "",
        "audit_decision": "PASS", "label": proposer.get("label", -1),
        "support_evidence": [], "add_evidence": [], "remove_evidence": [],
        "target": "NONE", "reason": "Zero-call acceptance.",
        "parsed_ok": True, "protocol_valid": True,
        "prompt_tokens": 0, "generated_tokens": 0, "latency_s": 0.0,
    }


def generate_adversary(model, tokenizer, prompt, action, proposer, visible_indices, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    decision = extract_field(raw, "AUDIT_DECISION").upper().strip()
    label = _label(raw)
    support = _indices(raw, "SUPPORT_EVIDENCE")
    add = _indices(raw, "ADD_EVIDENCE")
    remove = _indices(raw, "REMOVE_EVIDENCE")
    visible = set(visible_indices)
    p_label = proposer.get("label", -1)
    p_evidence = set(proposer.get("evidence", []))
    citations_valid = not bool((set(support) | set(add) | set(remove)) - visible)
    pass_valid = (
        decision == "PASS" and label == p_label and not add and not remove
    )
    if action == "A-LABEL":
        proposal_valid = decision == "PROPOSE" and label in VALID_LABELS and label != p_label and bool(support) and not add and not remove
    elif action == "A-COMPLETE":
        proposal_valid = decision == "PROPOSE" and label == p_label and bool(add) and not remove and not set(add) <= p_evidence
    elif action == "A-PRUNE":
        proposal_valid = decision == "PROPOSE" and label == p_label and bool(remove) and not add and set(remove) <= p_evidence and bool(p_evidence - set(remove))
    else:
        raise KeyError(action)
    parsed_ok = decision in {"PASS", "PROPOSE"} and label in VALID_LABELS
    return {
        "role": "Adversary", "strategy": action, "raw_output": raw,
        "audit_decision": decision or "UNKNOWN", "label": label,
        "support_evidence": support, "add_evidence": add, "remove_evidence": remove,
        "target": extract_field(raw, "TARGET").strip(),
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": parsed_ok, "protocol_valid": bool(parsed_ok and citations_valid and (pass_valid or proposal_valid)),
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens, "latency_s": latency,
    }


def generate_arbiter(model, tokenizer, prompt, adversary, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    supported = extract_field(raw, "PROPOSAL_SUPPORTED").upper().strip()
    necessary = extract_field(raw, "PROPOSAL_NECESSARY").upper().strip()
    decision = extract_field(raw, "DECISION").upper().strip()
    parsed_ok = supported in {"YES", "NO"} and necessary in {"YES", "NO"} and decision in {"ACCEPT", "REJECT"}
    accepted = bool(
        parsed_ok and adversary.get("audit_decision") == "PROPOSE"
        and adversary.get("protocol_valid") and supported == "YES"
        and necessary == "YES" and decision == "ACCEPT"
    )
    return {
        "role": "EditVerifier", "raw_output": raw, "proposal_supported": supported,
        "proposal_necessary": necessary, "decision": decision or "UNKNOWN",
        "accepted": accepted, "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": parsed_ok, "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens, "latency_s": latency,
    }


def apply_edit(proposer, adversary, arbiter):
    label = proposer.get("label", -1)
    evidence = set(proposer.get("evidence", []))
    source = "P"
    if not arbiter or not arbiter.get("accepted"):
        return label, sorted(evidence), source
    action = adversary.get("strategy")
    if action == "A-LABEL":
        label, source = adversary.get("label", label), "A-LABEL"
    elif action == "A-COMPLETE":
        evidence |= set(adversary.get("add_evidence", []))
        source = "A-COMPLETE"
    elif action == "A-PRUNE":
        evidence -= set(adversary.get("remove_evidence", []))
        source = "A-PRUNE"
    return label, sorted(evidence), source

