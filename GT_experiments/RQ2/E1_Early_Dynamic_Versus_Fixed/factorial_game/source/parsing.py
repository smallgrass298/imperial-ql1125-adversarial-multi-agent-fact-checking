"""Deterministic V5 output parsers and generation wrappers."""

from __future__ import annotations

import re
import time

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field
from game_theory_experiments_v4.parsing import (
    JUDGE_DIMENSIONS,
    generate_role,
    label_from_text,
    parse_adversary_protocol,
)

from .config import VALID_LABELS


def _system_message():
    from multiagent.agents import SYSTEM_MSG

    return SYSTEM_MSG


def _run(model, tokenizer, prompt, max_tokens):
    start = time.time()
    raw, prompt_tokens, generated_tokens = common.generate(
        model,
        tokenizer,
        _system_message(),
        [{"role": "user", "content": prompt}],
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
    )
    return raw, int(prompt_tokens), int(generated_tokens), time.time() - start


def _indices(raw, field):
    value = extract_field(raw, field)
    return sorted({int(item) for item in re.findall(r"\d+", value)})


def _reason(raw, field):
    return extract_field(raw, field).strip()


def generate_blind_verdict(model, tokenizer, prompt, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(
        model, tokenizer, prompt, max_tokens
    )
    label = label_from_text(extract_field(raw, "BLIND_VERDICT"))
    return {
        "role": "BlindJudge",
        "raw_output": raw,
        "label": label,
        "evidence": _indices(raw, "BLIND_EVIDENCE"),
        "reason": _reason(raw, "BLIND_REASON"),
        "parsed_ok": label in VALID_LABELS,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": float(latency),
    }


def _score(raw, role, dimension):
    value = extract_field(raw, f"{role}_{dimension}")
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    if not match:
        return 2.0
    return max(0.0, min(4.0, float(match.group(0))))


def generate_pair_assessment(model, tokenizer, prompt, max_tokens):
    raw, prompt_tokens, generated_tokens, latency = _run(
        model, tokenizer, prompt, max_tokens
    )
    scores = {
        role: {
            dimension.lower(): _score(raw, role, dimension)
            for dimension in JUDGE_DIMENSIONS
        }
        for role in ("P", "A", "B")
    }
    label = label_from_text(extract_field(raw, "PAIR_AWARE_VERDICT"))
    return {
        "role": "PairAwareJudge",
        "raw_output": raw,
        "scores": scores,
        "pair_aware_label": label,
        "pair_aware_evidence": _indices(raw, "PAIR_AWARE_EVIDENCE"),
        "pair_aware_reason": _reason(raw, "PAIR_AWARE_REASON"),
        "parsed_ok": label in VALID_LABELS,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_s": float(latency),
    }


__all__ = [
    "generate_blind_verdict",
    "generate_pair_assessment",
    "generate_role",
    "parse_adversary_protocol",
]
