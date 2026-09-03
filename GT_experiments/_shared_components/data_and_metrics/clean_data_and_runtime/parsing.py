"""Strict deterministic parsers and masked generation for V6.1."""

from __future__ import annotations

import re
import time

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field, extract_reason

from .config import AUDIT_DECISIONS, VALID_LABELS


def _system_message():
    from multiagent.agents import SYSTEM_MSG
    return SYSTEM_MSG


def _run(model, tokenizer, prompt, max_tokens):
    import torch

    started = time.time()
    chat = [
        {"role": "system", "content": _system_message()},
        {"role": "user", "content": prompt},
    ]
    encoded = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt"
    )
    input_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
    input_ids = input_ids.to(model.device)
    # A single unpadded prompt has an all-one mask. Passing it explicitly is
    # essential because Llama's pad token equals EOS; V6 omitted this and
    # transformers warned that it could not infer a reliable mask.
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
    prompt_tokens = int(input_ids.shape[1])
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    new_tokens = output[0][prompt_tokens:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    generated_tokens = int(new_tokens.shape[0])
    return raw, int(prompt_tokens), int(generated_tokens), float(time.time() - started)


def _label(raw, field="VERDICT"):
    value = extract_field(raw, field)
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def _indices(raw, field):
    return sorted({int(value) for value in re.findall(r"\d+", extract_field(raw, field))})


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
        "reason": extract_reason(raw),
        "parsed_ok": label in VALID_LABELS,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": latency,
    }


def generate_adversary(model, tokenizer, prompt, action, proposer, visible_indices, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    label = common.parse_label(raw, scan_from_end=False)
    evidence = sorted(common.parse_evidence_indices(raw))
    decision = extract_field(raw, "AUDIT_DECISION").upper().strip()
    finding = extract_field(raw, "FINDING").upper().strip()
    target = extract_field(raw, "CHALLENGE_TARGET").strip()
    same = label in VALID_LABELS and label == proposer.get("label")
    protocol_valid = (
        label in VALID_LABELS
        and decision in AUDIT_DECISIONS
        and not (set(evidence) - set(visible_indices))
        and (
            (decision == "ACCEPT" and same)
            or (decision == "CHALLENGE" and not same and bool(evidence) and target.upper() not in {"", "NONE"})
            or (decision == "REPAIR" and same and bool(evidence) and set(evidence) != set(proposer.get("evidence", [])))
        )
    )
    return {
        "role": "Adversary",
        "strategy": action,
        "raw_output": raw,
        "audit_decision": decision or "UNKNOWN",
        "label": label,
        "evidence": evidence,
        "challenge_target": target,
        "finding": finding,
        "reason": extract_reason(raw),
        "parsed_ok": label in VALID_LABELS,
        "protocol_valid": bool(protocol_valid),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": latency,
    }


def synthetic_accept(proposer):
    return {
        "role": "Adversary",
        "strategy": "A-ACCEPT",
        "raw_output": "",
        "audit_decision": "ACCEPT",
        "label": proposer.get("label", -1),
        "evidence": list(proposer.get("evidence", [])),
        "challenge_target": "NONE",
        "finding": "NOT_FOUND",
        "reason": "The learned policy accepts without an additional LLM audit.",
        "parsed_ok": proposer.get("label") in VALID_LABELS,
        "protocol_valid": proposer.get("label") in VALID_LABELS,
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "latency_s": 0.0,
    }


def generate_arbiter(model, tokenizer, prompt, visible_indices, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(model, tokenizer, prompt, max_tokens)
    label = _label(raw, "FINAL_VERDICT")
    evidence = _indices(raw, "FINAL_EVIDENCE")
    source = extract_field(raw, "ADOPT_SOURCE").upper().strip()
    parsed = label in VALID_LABELS and source in {"P", "A", "J"}
    return {
        "role": "EvidenceCommitmentJudge",
        "raw_output": raw,
        "p_report_valid": extract_field(raw, "P_REPORT_VALID").upper().strip(),
        "a_audit_valid": extract_field(raw, "A_AUDIT_VALID").upper().strip(),
        "source": source or "UNKNOWN",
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
