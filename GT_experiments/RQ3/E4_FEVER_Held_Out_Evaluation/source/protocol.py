from __future__ import annotations

import re
import time
from collections.abc import Iterable

from .model_runtime import generate

from .config import (
    A_MAX_TOKENS,
    A_RETRY_TOKENS,
    J_MAX_TOKENS,
    P_MAX_TOKENS,
    P_RETRY_TOKENS,
)
from .prompts import (
    SYSTEM_MSG,
    adversary_prompt,
    adversary_retry_prompt,
    judge_prompt,
    proposer_prompt,
    proposer_retry_prompt,
    report_block,
)


VALID_LABELS = {0, 1}
SCORE_KEYS = ("D", "C", "E", "K", "H")
SCORE_WEIGHTS = {"D": 0.35, "C": 0.25, "E": 0.20, "K": 0.20, "H": -0.25}


def _field(raw: str, name: str) -> str:
    values = re.findall(rf"^\s*{re.escape(name)}\s*:\s*(.*?)\s*$", raw, re.I | re.M)
    return values[0].strip() if len(values) == 1 else ""


def _indices(value: str) -> list[int]:
    return sorted({int(item) for item in re.findall(r"\d+", value)})


def _label(value: str) -> int:
    return {"SUPPORTS": 0, "REFUTES": 1}.get(str(value).strip().upper(), -1)


def _lines(raw: str) -> list[str]:
    return [line.strip() for line in raw.strip().splitlines() if line.strip()]


def _generate(model, tokenizer, prompt: str, max_tokens: int, seed: int, system: str) -> dict:
    started = time.time()
    # collect_proposer.generate supplies an explicit attention mask and greedy
    # decoding. Its system message has the same evidence-only contract.
    raw, prompt_tokens, generated_tokens, latency = generate(
        model, tokenizer, prompt, int(max_tokens), system_message=system
    )
    return {
        "raw_output": str(raw).strip(),
        "prompt_tokens": int(prompt_tokens),
        "generated_tokens": int(generated_tokens),
        "latency_s": float(latency),
        "seed": int(seed),
    }


def parse_proposer(raw: str, visible: Iterable[int], action: str) -> dict:
    label = _label(_field(raw, "VERDICT"))
    evidence = _indices(_field(raw, "EVIDENCE_SENTENCES"))
    reason = _field(raw, "REASON")
    visible = {int(value) for value in visible}
    reasons = []
    if len(_lines(raw)) != 3:
        reasons.append("expected exactly three fields")
    if label not in VALID_LABELS:
        reasons.append("invalid verdict")
    if not evidence:
        reasons.append("empty evidence")
    if set(evidence) - visible:
        reasons.append("non-visible evidence")
    if not reason:
        reasons.append("missing reason")
    return {
        "role": "Proposer",
        "strategy": action,
        "label": label,
        "evidence": evidence,
        "reason": reason[:500],
        "parsed_ok": not reasons,
        "protocol_valid": not reasons,
        "protocol_failure_reasons": reasons,
        "raw_output": raw,
    }


def generate_proposer(model, tokenizer, row: dict, action: str, seed: int) -> dict:
    prompt = proposer_prompt(action, row["statement"], row["numbered_ruling"])
    first = _generate(model, tokenizer, prompt, P_MAX_TOKENS, seed, SYSTEM_MSG)
    parsed = parse_proposer(first["raw_output"], row["visible_evidence_indices"], action)
    parsed.update(first)
    parsed["retry_called"] = False
    if parsed["parsed_ok"]:
        return parsed
    retry_prompt = proposer_retry_prompt(prompt, first["raw_output"])
    second = _generate(model, tokenizer, retry_prompt, P_RETRY_TOKENS, seed + 1, SYSTEM_MSG)
    repaired = parse_proposer(second["raw_output"], row["visible_evidence_indices"], action)
    repaired.update({
        "prompt_tokens": first["prompt_tokens"] + second["prompt_tokens"],
        "generated_tokens": first["generated_tokens"] + second["generated_tokens"],
        "latency_s": first["latency_s"] + second["latency_s"],
        "seed": seed,
        "retry_called": True,
        "first_raw_output": first["raw_output"],
    })
    return repaired


def _parse_label_challenge(raw: str, proposer: dict, visible: set[int]) -> dict:
    action = _field(raw, "ACTION").upper().replace("-", "_")
    label = _label(_field(raw, "VERDICT"))
    evidence = _indices(_field(raw, "EVIDENCE_SENTENCES"))
    target = _field(raw, "TARGET_ATOMIC_FACT")
    counter = _indices(_field(raw, "COUNTEREVIDENCE_SENTENCES"))
    reason = _field(raw, "REASON")
    reasons = []
    if len(_lines(raw)) != 6:
        reasons.append("expected exactly six fields")
    if action not in {"LABEL_CHALLENGE", "NO_CHANGE"}:
        reasons.append("invalid label action")
    if label not in VALID_LABELS:
        reasons.append("invalid verdict")
    if not evidence or set(evidence) - visible or set(counter) - visible:
        reasons.append("invalid evidence")
    if not reason:
        reasons.append("missing reason")
    if action == "LABEL_CHALLENGE":
        if label == proposer.get("label"):
            reasons.append("label challenge preserved P label")
        if target.strip().upper() in {"", "NONE", "CLAIM", "LABEL"}:
            reasons.append("label challenge lacks concrete target")
        if not counter or set(counter) - set(evidence):
            reasons.append("counterevidence missing from final evidence")
    else:
        if label != proposer.get("label"):
            reasons.append("no-change altered P label")
        # A no-change is executable even if it paraphrases the evidence set.
        label = int(proposer.get("label", -1))
        evidence = sorted({int(value) for value in proposer.get("evidence", [])})
        target, counter = "NONE", []
    return {
        "role": "Adversary",
        "strategy": "A-LABEL-CHALLENGE",
        "action": action,
        "label": label,
        "evidence": evidence,
        "target_atomic_fact": target[:500],
        "counterevidence": counter,
        "reason": reason[:500],
        "parsed_ok": not reasons,
        "protocol_valid": not reasons,
        "protocol_failure_reasons": reasons,
        "raw_output": raw,
    }


def _parse_evidence_challenge(raw: str, proposer: dict, visible: set[int]) -> dict:
    action = _field(raw, "ACTION").upper().replace("-", "_")
    label = _label(_field(raw, "VERDICT"))
    evidence = _indices(_field(raw, "EVIDENCE_SENTENCES"))
    added = _indices(_field(raw, "ADDED_SENTENCES"))
    removed = _indices(_field(raw, "REMOVED_SENTENCES"))
    reason = _field(raw, "REASON")
    p_evidence = sorted({int(value) for value in proposer.get("evidence", [])})
    reasons = []
    if len(_lines(raw)) != 6:
        reasons.append("expected exactly six fields")
    if action not in {"EVIDENCE_CHALLENGE", "NO_CHANGE"}:
        reasons.append("invalid evidence action")
    if label != proposer.get("label"):
        reasons.append("evidence challenge altered P label")
    if not evidence or (set(evidence) | set(added) | set(removed)) - visible:
        reasons.append("invalid evidence")
    if not reason:
        reasons.append("missing reason")
    if action == "EVIDENCE_CHALLENGE":
        expected = sorted((set(p_evidence) | set(added)) - set(removed))
        if not added and not removed:
            reasons.append("evidence challenge proposed no edit")
        if evidence != expected:
            reasons.append("revised evidence is inconsistent with add/remove fields")
    else:
        label = int(proposer.get("label", -1))
        evidence, added, removed = p_evidence, [], []
    return {
        "role": "Adversary",
        "strategy": "A-EVIDENCE-CHALLENGE",
        "action": action,
        "label": label,
        "evidence": evidence,
        "added_evidence": added,
        "removed_evidence": removed,
        "reason": reason[:500],
        "parsed_ok": not reasons,
        "protocol_valid": not reasons,
        "protocol_failure_reasons": reasons,
        "raw_output": raw,
    }


def parse_adversary(raw: str, proposer: dict, visible: Iterable[int], strategy: str) -> dict:
    visible_set = {int(value) for value in visible}
    if strategy == "A-LABEL-CHALLENGE":
        return _parse_label_challenge(raw, proposer, visible_set)
    if strategy == "A-EVIDENCE-CHALLENGE":
        return _parse_evidence_challenge(raw, proposer, visible_set)
    raise ValueError(f"unknown active A strategy {strategy!r}")


def generate_adversary(
    model,
    tokenizer,
    row: dict,
    proposer: dict,
    strategy: str,
    seed: int,
    evidence_for_a: str | None = None,
) -> dict:
    evidence = evidence_for_a or row["numbered_ruling"]
    prompt = adversary_prompt(
        strategy,
        row["statement"],
        evidence,
        report_block("Proposer", proposer),
    )
    first = _generate(model, tokenizer, prompt, A_MAX_TOKENS, seed, SYSTEM_MSG)
    parsed = parse_adversary(first["raw_output"], proposer, row["visible_evidence_indices"], strategy)
    parsed.update(first)
    parsed["retry_called"] = False
    if parsed["parsed_ok"]:
        return parsed
    retry_prompt = adversary_retry_prompt(prompt, first["raw_output"], parsed["protocol_failure_reasons"])
    second = _generate(model, tokenizer, retry_prompt, A_RETRY_TOKENS, seed + 1, SYSTEM_MSG)
    repaired = parse_adversary(second["raw_output"], proposer, row["visible_evidence_indices"], strategy)
    repaired.update({
        "prompt_tokens": first["prompt_tokens"] + second["prompt_tokens"],
        "generated_tokens": first["generated_tokens"] + second["generated_tokens"],
        "latency_s": first["latency_s"] + second["latency_s"],
        "seed": seed,
        "retry_called": True,
        "first_raw_output": first["raw_output"],
    })
    return repaired


_SCORES = re.compile(
    r"^\s*([XY])_SCORES\s*:\s*D\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"C\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*E\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"K\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*H\s*=\s*(-?\d+(?:\.\d+)?)\s*$",
    re.I,
)


def linear_score(scores: dict[str, float]) -> float:
    return float(sum(SCORE_WEIGHTS[key] * scores[key] for key in SCORE_KEYS))


def parse_judge(raw: str, x_side: str, y_side: str) -> dict:
    reasons, parsed = [], {}
    lines = _lines(raw)
    if len(lines) != 3:
        reasons.append("expected exactly three fields")
    for side, line in zip(("X", "Y"), lines[:2]):
        match = _SCORES.fullmatch(line)
        if not match or match.group(1).upper() != side:
            reasons.append(f"invalid {side} scores")
            continue
        values = [float(value) for value in match.groups()[1:]]
        if any(value < 0.0 or value > 5.0 for value in values):
            reasons.append(f"{side} score outside 0-5")
        else:
            parsed[side] = dict(zip(SCORE_KEYS, values))
    decision = _field(raw, "DECISION").upper()
    if decision not in {"X", "Y"}:
        reasons.append("invalid decision")
    if set(parsed) == {"X", "Y"} and decision in {"X", "Y"}:
        other = "Y" if decision == "X" else "X"
        if linear_score(parsed[decision]) + 1.0e-12 < linear_score(parsed[other]):
            reasons.append("decision contradicts linear scores")
    by_side = {x_side: parsed.get("X"), y_side: parsed.get("Y")}
    valid = not reasons and set(parsed) == {"X", "Y"}
    return {
        "role": "SingleAnonymousLinearJudge",
        "raw_output": raw,
        "candidate_order": {"X": x_side, "Y": y_side},
        "scores": by_side,
        "p_linear_score": linear_score(by_side["P"]) if valid else None,
        "a_linear_score": linear_score(by_side["A"]) if valid else None,
        "selected_side": ({"X": x_side, "Y": y_side}.get(decision) if valid else None),
        "parsed_ok": valid,
        "protocol_valid": valid,
        "protocol_failure_reasons": reasons,
    }


def generate_judge(model, tokenizer, row: dict, proposer: dict, adversary: dict, seed: int) -> dict:
    prompt, x_side, y_side = judge_prompt(
        row["statement"], row["numbered_ruling"], row["claim_key"], proposer, adversary
    )
    generated = _generate(
        model,
        tokenizer,
        prompt,
        J_MAX_TOKENS,
        seed,
        "You are a concise anonymous evidence-scoring referee.",
    )
    parsed = parse_judge(generated["raw_output"], x_side, y_side)
    parsed.update(generated)
    parsed["retry_called"] = False
    return parsed


def accept_report(proposer: dict) -> dict:
    return {
        "role": "Adversary",
        "strategy": "A-ACCEPT",
        "action": "ACCEPT",
        "label": int(proposer.get("label", -1)),
        "evidence": sorted({int(value) for value in proposer.get("evidence", [])}),
        "reason": "No adversarial intervention is made.",
        "parsed_ok": bool(proposer.get("parsed_ok")),
        "protocol_valid": bool(proposer.get("parsed_ok")),
        "protocol_failure_reasons": [],
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "latency_s": 0.0,
        "retry_called": False,
        "raw_output": "",
    }
