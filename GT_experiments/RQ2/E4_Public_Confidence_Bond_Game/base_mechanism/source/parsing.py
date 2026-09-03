"""Strict V13 protocol parsers, one A format retry, and a single-call Judge."""

from __future__ import annotations

import inspect
import re
import time
from collections.abc import Callable, Iterable

from multiagent import common

from .prompts import (
    BOND_LEAK_RE,
    adversary_prompt,
    adversary_retry_prompt,
    build_anonymous_judge_prompt,
    normalise_bond,
)


VALID_LABELS = {0, 1, 2}
ERROR_TYPES = {
    "NONE",
    "CONTRADICTION",
    "ATTRIBUTION",
    "DATE_QUANTITY",
    "SCOPE",
    "MISSING_SUPPORT",
    "LABEL_BOUNDARY",
}
ADVERSARY_FIELDS = (
    "AUDIT_DECISION",
    "AUDITED_VERDICT",
    "TARGET_ATOMIC_FACT",
    "TARGET_IMPORTANCE",
    "ERROR_TYPE",
    "DECISIVE_EVIDENCE_SENTENCES",
    "EVIDENCE_SENTENCES",
    "REASON",
)
SCORE_KEYS = ("D", "C", "E", "K", "H")
SCORE_WEIGHTS = {"D": 0.35, "C": 0.25, "E": 0.20, "K": 0.20, "H": -0.25}

DEFAULT_A_MAX_TOKENS = 260
DEFAULT_A_RETRY_TOKENS = 220
DEFAULT_J_MAX_TOKENS = 96
DEFAULT_J_RETRY_TOKENS = 80


def _field_values(raw: str, field: str) -> list[str]:
    pattern = re.compile(rf"^\s*{re.escape(field)}\s*:\s*(.*?)\s*$", re.I | re.M)
    return [match.strip() for match in pattern.findall(raw)]


def _one_field(raw: str, field: str) -> str:
    values = _field_values(raw, field)
    return values[0] if len(values) == 1 else ""


def _label_from_value(value: str) -> int:
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def _indices_from_value(value: str) -> list[int]:
    return sorted({int(item) for item in re.findall(r"\d+", value)})


def _ordered_protocol_lines(raw: str) -> list[str]:
    return [line.strip() for line in raw.strip().splitlines() if line.strip()]


def parse_proposer(raw: str, visible_indices: Iterable[int]) -> dict:
    """Parse the unchanged strong A3 P report for V13 bookkeeping."""

    label = common.parse_label(raw, scan_from_end=False)
    evidence = sorted(common.parse_evidence_indices(raw))
    visible = {int(value) for value in visible_indices}
    reasons = []
    if label not in VALID_LABELS:
        reasons.append("invalid proposer verdict")
    if not evidence:
        reasons.append("empty proposer evidence")
    if set(evidence) - visible:
        reasons.append("proposer cited non-visible evidence")
    reason = _one_field(raw, "REASON")
    if not reason:
        reasons.append("missing proposer reason")
    return {
        "role": "Proposer",
        "raw_output": raw,
        "label": label,
        "evidence": evidence,
        "reason": reason[:500],
        "parsed_ok": not reasons,
        "protocol_valid": not reasons,
        "citations_valid": not bool(set(evidence) - visible),
        "protocol_failure_reasons": reasons,
    }


parse_original_proposer = parse_proposer


def _target_is_concrete(target: str) -> bool:
    cleaned = " ".join(target.split()).strip(" .")
    vague = {
        "",
        "NONE",
        "CLAIM",
        "THE CLAIM",
        "LABEL",
        "THE LABEL",
        "EVIDENCE",
        "THE EVIDENCE",
        "P'S CLAIM",
        "PROPOSER CLAIM",
        "PROPOSER'S CLAIM",
    }
    words = re.findall(r"[A-Za-z0-9]+", cleaned)
    return cleaned.upper() not in vague and len(cleaned) >= 8 and len(words) >= 2


def parse_adversary(
    raw: str,
    proposer: dict,
    visible_indices: Iterable[int],
    bond: str,
) -> dict:
    """Strictly parse the eight-field ACCEPT/CHALLENGE protocol."""

    canonical_bond = normalise_bond(bond)
    decision = _one_field(raw, "AUDIT_DECISION").upper()
    label = _label_from_value(_one_field(raw, "AUDITED_VERDICT"))
    target = _one_field(raw, "TARGET_ATOMIC_FACT").strip()
    importance = _one_field(raw, "TARGET_IMPORTANCE").upper()
    error_type = _one_field(raw, "ERROR_TYPE").upper()
    decisive = _indices_from_value(_one_field(raw, "DECISIVE_EVIDENCE_SENTENCES"))
    evidence = _indices_from_value(_one_field(raw, "EVIDENCE_SENTENCES"))
    reason = _one_field(raw, "REASON").strip()
    visible = {int(value) for value in visible_indices}
    p_label = proposer.get("label", -1)
    p_evidence = sorted({int(value) for value in proposer.get("evidence", [])})

    reasons = []
    lines = _ordered_protocol_lines(raw)
    line_fields = [line.split(":", 1)[0].strip().upper() for line in lines if ":" in line]
    if len(lines) != len(ADVERSARY_FIELDS) or line_fields != list(ADVERSARY_FIELDS):
        reasons.append("expected exactly eight ordered protocol lines")
    for field in ADVERSARY_FIELDS:
        count = len(_field_values(raw, field))
        if count != 1:
            reasons.append(f"expected one {field}")
    if decision not in {"ACCEPT", "CHALLENGE"}:
        reasons.append("invalid audit decision")
    if label not in VALID_LABELS:
        reasons.append("invalid audited verdict")
    if not evidence:
        reasons.append("empty audited evidence")
    if set(evidence) - visible or set(decisive) - visible:
        reasons.append("non-visible citation")
    if reason == "":
        reasons.append("missing reason")
    if BOND_LEAK_RE.search(raw):
        reasons.append("response would reveal the hidden bond to Judge")
    if importance not in {"CORE", "SECONDARY", "NONE"}:
        reasons.append("invalid target importance")
    if error_type not in ERROR_TYPES:
        reasons.append("invalid error type")

    if decision == "ACCEPT":
        if label != p_label:
            reasons.append("accept changed proposer label")
        if evidence != p_evidence:
            reasons.append("accept changed proposer evidence")
        if target.upper() != "NONE":
            reasons.append("accept named an attack target")
        if importance != "NONE":
            reasons.append("accept assigned target importance")
        if error_type != "NONE":
            reasons.append("accept assigned an error type")
        if decisive:
            reasons.append("accept supplied decisive counterevidence")
    elif decision == "CHALLENGE":
        if label == p_label:
            reasons.append("challenge preserved proposer label")
        if not _target_is_concrete(target):
            reasons.append("challenge lacks an exact atomic target")
        if importance not in {"CORE", "SECONDARY"}:
            reasons.append("challenge lacks target importance")
        if error_type == "NONE":
            reasons.append("challenge lacks an error type")
        if not decisive:
            reasons.append("challenge lacks decisive evidence")
        if set(decisive) - set(evidence):
            reasons.append("decisive evidence absent from final evidence set")

    valid = not reasons
    return {
        "role": "Adversary",
        "strategy": decision,
        "action": decision,
        "bond_observed": canonical_bond,
        "raw_output": raw,
        "decision": decision,
        "label": label,
        "evidence": evidence,
        "target_atomic_fact": target,
        "target_importance": importance,
        "error_type": error_type,
        "decisive_evidence": decisive,
        "reason": reason[:500],
        "parsed_ok": valid,
        "protocol_valid": valid,
        "citations_valid": not bool((set(evidence) | set(decisive)) - visible),
        "protocol_failure_reasons": reasons,
    }


_SCORE_LINE = re.compile(
    r"^\s*([XY])_SCORES\s*:\s*"
    r"D\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"C\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"E\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"K\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"H\s*=\s*(-?\d+(?:\.\d+)?)\s*$",
    re.I,
)


def linear_score(scores: dict[str, float]) -> float:
    return float(sum(SCORE_WEIGHTS[key] * float(scores[key]) for key in SCORE_KEYS))


def parse_judge(raw: str, x_side: str, y_side: str) -> dict:
    """Parse exactly two anonymous D/C/E/K/H score lines."""

    reasons = []
    if {x_side, y_side} != {"P", "A"} or x_side == y_side:
        raise ValueError("x_side and y_side must be the distinct values 'P' and 'A'")
    lines = _ordered_protocol_lines(raw)
    parsed: dict[str, dict[str, float]] = {}
    if len(lines) != 2:
        reasons.append("expected exactly two score lines")
    for expected, line in zip(("X", "Y"), lines):
        match = _SCORE_LINE.fullmatch(line)
        if not match or match.group(1).upper() != expected:
            reasons.append(f"invalid {expected}_SCORES")
            continue
        values = [float(value) for value in match.groups()[1:]]
        if any(value < 0.0 or value > 5.0 for value in values):
            reasons.append(f"{expected} score outside 0-5")
            continue
        parsed[expected] = dict(zip(SCORE_KEYS, values))
    if set(parsed) != {"X", "Y"} and not reasons:
        reasons.append("missing score line")

    valid = not reasons and set(parsed) == {"X", "Y"}
    by_side = {
        x_side: parsed.get("X"),
        y_side: parsed.get("Y"),
    }
    p_score = linear_score(by_side["P"]) if valid else None
    a_score = linear_score(by_side["A"]) if valid else None
    return {
        "role": "SingleAnonymousLinearJudge",
        "raw_output": raw,
        "candidate_order": {"X": x_side, "Y": y_side},
        "scores": by_side,
        "p_scores": by_side["P"],
        "a_scores": by_side["A"],
        "p_linear_score": p_score,
        "a_linear_score": a_score,
        "parsed_ok": valid,
        "protocol_valid": valid,
        "protocol_failure_reasons": reasons,
    }


def _generate(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int,
    seed: int,
    system_message: str,
) -> tuple[str, int, int, float]:
    import torch

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt},
    ]
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    input_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
    input_ids = input_ids.to(model.device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    started = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=int(max_tokens),
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][input_ids.shape[1] :]
    return (
        tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
        int(input_ids.shape[1]),
        int(new_tokens.shape[0]),
        float(time.time() - started),
    )


def _with_retry(
    model,
    tokenizer,
    prompt: str,
    parser: Callable[[str], dict],
    retry_builder: Callable[[str, str, list[str]], str],
    seed: int,
    max_tokens: int,
    retry_max_tokens: int,
    system_message: str,
) -> dict:
    raw, prompt_tokens, generated_tokens, latency = _generate(
        model, tokenizer, prompt, max_tokens, seed, system_message
    )
    result = parser(raw)
    result.update(
        {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "latency_s": latency,
            "retry_called": False,
        }
    )
    if result["parsed_ok"]:
        return result

    retry = retry_builder(prompt, raw, result["protocol_failure_reasons"])
    raw2, prompt_tokens2, generated_tokens2, latency2 = _generate(
        model, tokenizer, retry, retry_max_tokens, seed + 1, system_message
    )
    repaired = parser(raw2)
    repaired.update(
        {
            "prompt_tokens": prompt_tokens + prompt_tokens2,
            "generated_tokens": generated_tokens + generated_tokens2,
            "latency_s": latency + latency2,
            "retry_called": True,
            "first_raw_output": raw,
        }
    )
    return repaired


def generate_adversary(
    model,
    tokenizer,
    statement: str,
    evidence: str,
    proposer_block: str,
    bond: str,
    proposer: dict,
    visible_indices: Iterable[int],
    seed: int,
    max_tokens: int = DEFAULT_A_MAX_TOKENS,
    retry_max_tokens: int = DEFAULT_A_RETRY_TOKENS,
) -> dict:
    """Generate one public-information A move, retrying format at most once."""

    prompt = adversary_prompt(statement, evidence, proposer_block, bond)
    return _with_retry(
        model,
        tokenizer,
        prompt,
        lambda raw: parse_adversary(raw, proposer, visible_indices, bond),
        adversary_retry_prompt,
        seed,
        max_tokens,
        retry_max_tokens,
        "You are a precise evidence-grounded adversarial fact-checking auditor.",
    )


def generate_judge(
    model,
    tokenizer,
    statement: str,
    evidence: str,
    claim_key: str,
    proposer: dict,
    adversary: dict,
    seed: int,
    max_tokens: int = DEFAULT_J_MAX_TOKENS,
    retry_max_tokens: int = DEFAULT_J_RETRY_TOKENS,
) -> dict:
    """Generate exactly one anonymous Judge move with no second model call.

    A malformed response fails closed to P in :func:`payoffs.resolve_outcome`.
    This is intentionally stricter than A's format repair: the mechanism has
    one Judge role and exactly one Judge generation per valid challenge.
    ``retry_max_tokens`` is retained only for CLI/API compatibility and is not
    consumed.
    """

    prompt, x_side, y_side = build_anonymous_judge_prompt(
        statement, evidence, claim_key, proposer, adversary
    )
    raw, prompt_tokens, generated_tokens, latency = _generate(
        model,
        tokenizer,
        prompt,
        max_tokens,
        seed,
        "You are a concise anonymous evidence-scoring referee.",
    )
    result = parse_judge(raw, x_side, y_side)
    result.update(
        {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "latency_s": latency,
            "retry_called": False,
            "retry_allowed": False,
        }
    )
    return result


def public_generation_parameters(function: Callable) -> tuple[str, ...]:
    """Small audit helper used by protocol tests and preflight checks."""

    return tuple(inspect.signature(function).parameters)
