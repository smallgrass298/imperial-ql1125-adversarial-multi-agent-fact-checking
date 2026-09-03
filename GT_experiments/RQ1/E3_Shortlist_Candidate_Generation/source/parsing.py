"""Strict candidate-ID parser and edit verifier for V8.5."""

from __future__ import annotations

from game_theory_experiments_v2.run_experiment import extract_field
from game_theory_experiments_v6_1.parsing import _run


def generate_adversary(model, tokenizer, prompt, action, proposer, candidates, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    decision = extract_field(raw, "DECISION").upper().strip()
    candidate_id = extract_field(raw, "CANDIDATE_ID").upper().strip()
    by_id = {item["candidate_id"].upper(): item for item in candidates}
    selected = by_id.get(candidate_id)
    pass_valid = decision == "PASS" and candidate_id in {"", "NONE"}
    select_valid = decision == "SELECT" and selected is not None
    protocol_valid = pass_valid or select_valid
    index = int(selected["index"]) if selected else None
    add = [index] if select_valid and action == "A-COMPLETE" else []
    remove = [index] if select_valid and action == "A-PRUNE" else []
    p_evidence = set(proposer.get("evidence", []))
    if action == "A-COMPLETE":
        edit_valid = not add or add[0] not in p_evidence
    elif action == "A-PRUNE":
        edit_valid = not remove or (remove[0] in p_evidence and bool(p_evidence - set(remove)))
    else:
        raise KeyError(action)
    protocol_valid = bool(protocol_valid and edit_valid)
    return {
        "role": "Adversary", "strategy": action, "raw_output": raw,
        "audit_decision": "PROPOSE" if select_valid else "PASS" if pass_valid else "INVALID",
        "simple_decision": decision or "UNKNOWN", "candidate_id": candidate_id or "UNKNOWN",
        "selected_index": index, "label": proposer.get("label", -1),
        "support_evidence": [index] if index is not None else [],
        "add_evidence": add, "remove_evidence": remove,
        "target": extract_field(raw, "ERROR_TYPE").upper().strip(),
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": decision in {"PASS", "SELECT"},
        "protocol_valid": protocol_valid,
        "candidate_evidence": sorted((p_evidence - set(remove)) | set(add)),
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
        "latency_s": latency,
    }


def generate_verifier(model, tokenizer, prompt, adversary, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    supported = extract_field(raw, "PROPOSAL_SUPPORTED").upper().strip()
    necessary = extract_field(raw, "PROPOSAL_NECESSARY").upper().strip()
    decision = extract_field(raw, "DECISION").upper().strip()
    parsed = supported in {"YES", "NO"} and necessary in {"YES", "NO"} and decision in {"ACCEPT", "REJECT"}
    accepted = bool(
        parsed and adversary.get("protocol_valid")
        and adversary.get("audit_decision") == "PROPOSE"
        and supported == "YES" and necessary == "YES" and decision == "ACCEPT"
    )
    return {
        "role": "CandidateEditVerifier", "raw_output": raw,
        "proposal_supported": supported, "proposal_necessary": necessary,
        "decision": decision or "UNKNOWN", "accepted": accepted,
        "reason": extract_field(raw, "REASON").strip(), "parsed_ok": parsed,
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
        "latency_s": latency,
    }

