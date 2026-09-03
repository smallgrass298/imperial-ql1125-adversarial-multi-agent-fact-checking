"""Strict parsers and role-log construction for V4."""

from __future__ import annotations

import re
import time

from multiagent import common

from game_theory_experiments_v2.run_experiment import extract_field, extract_reason

from .config import VALID_LABELS


ERROR_TYPES = {
    "NONE",
    "LABEL_BOUNDARY",
    "MISREAD_EVIDENCE",
    "IGNORED_COMPONENT",
    "UNSUPPORTED_REASONING",
    "INVALID_CITATION",
    "INDEPENDENT_DISAGREEMENT",
}


def label_from_text(value):
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def generate_role(model, tokenizer, prompt, role, strategy, max_tokens):
    start = time.time()
    raw, prompt_tokens, generated_tokens = common.generate(
        model,
        tokenizer,
        common_system_message(),
        [{"role": "user", "content": prompt}],
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
    )
    return {
        "role": role,
        "strategy": strategy,
        "raw_output": raw,
        "label": common.parse_label(raw, scan_from_end=False),
        "evidence": sorted(common.parse_evidence_indices(raw)),
        "reason": extract_reason(raw),
        "parsed_ok": common.parse_label(raw, scan_from_end=False) in VALID_LABELS,
        "prompt_tokens": int(prompt_tokens),
        "generated_tokens": int(generated_tokens),
        "latency_s": float(time.time() - start),
    }


def common_system_message():
    # Kept behind a function so tests can import this module without loading a
    # model or mutating the shared original A3 prompt module.
    from multiagent.agents import SYSTEM_MSG

    return SYSTEM_MSG


def parse_adversary_protocol(adversary, proposer_label):
    output = dict(adversary)
    both_valid = (
        proposer_label in VALID_LABELS and output["label"] in VALID_LABELS
    )
    same = both_valid and proposer_label == output["label"]
    derived = (
        "CONFIRM"
        if same
        else ("CHALLENGE" if both_valid else "UNKNOWN")
    )
    if output["strategy"] == "AS-INDEPENDENT":
        output.update(
            {
                "action": derived,
                "declared_decision": "NOT_OBSERVED",
                "proposer_error_found": (
                    "YES" if derived == "CHALLENGE" else "NO"
                ),
                "error_type": (
                    "INDEPENDENT_DISAGREEMENT"
                    if derived == "CHALLENGE"
                    else "NONE"
                ),
                "checked_component": "INDEPENDENT_FULL_CLAIM",
                "protocol_valid": derived in {"CONFIRM", "CHALLENGE"},
            }
        )
        return output

    declared = extract_field(output["raw_output"], "DECISION").upper()
    error_found = extract_field(
        output["raw_output"], "PROPOSER_ERROR_FOUND"
    ).upper()
    error_type = extract_field(output["raw_output"], "ERROR_TYPE").upper()
    checked = extract_field(output["raw_output"], "CHECKED_COMPONENT")
    valid = (
        derived in {"CONFIRM", "CHALLENGE"}
        and declared == derived
        and error_found == ("YES" if derived == "CHALLENGE" else "NO")
        and error_type in ERROR_TYPES
        and (
            (derived == "CONFIRM" and error_type == "NONE")
            or (
                derived == "CHALLENGE"
                and error_type not in {"", "NONE"}
                and bool(checked.strip())
                and bool(output["evidence"])
            )
        )
    )
    output.update(
        {
            "action": derived,
            "declared_decision": declared or "UNKNOWN",
            "proposer_error_found": error_found or "UNKNOWN",
            "error_type": error_type or "UNKNOWN",
            "checked_component": checked,
            "protocol_valid": bool(valid),
        }
    )
    return output


JUDGE_DIMENSIONS = (
    "GROUNDING",
    "COVERAGE",
    "LABEL_REASON",
    "CITATION_QUALITY",
    "CORE_FACT",
)


def _score(raw, role, dimension):
    value = extract_field(raw, f"{role}_{dimension}")
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    if not match:
        return 2.0
    return max(0.0, min(4.0, float(match.group(0))))


def parse_judge_assessment(raw, prompt_tokens, generated_tokens, latency_s):
    scores = {
        role: {
            dimension.lower(): _score(raw, role, dimension)
            for dimension in JUDGE_DIMENSIONS
        }
        for role in ("P", "A")
    }
    verdict_text = extract_field(raw, "INDEPENDENT_VERDICT")
    evidence_text = extract_field(raw, "INDEPENDENT_EVIDENCE")
    evidence = [int(value) for value in re.findall(r"\d+", evidence_text)]
    label = label_from_text(verdict_text)
    return {
        "role": "JudgeScorer",
        "raw_output": raw,
        "scores": scores,
        "independent_label": label,
        "independent_evidence": sorted(set(evidence)),
        "reason": extract_reason(raw),
        "parsed_ok": label in VALID_LABELS,
        "prompt_tokens": int(prompt_tokens),
        "generated_tokens": int(generated_tokens),
        "latency_s": float(latency_s),
    }


def generate_judge_assessment(model, tokenizer, prompt, max_tokens):
    start = time.time()
    raw, prompt_tokens, generated_tokens = common.generate(
        model,
        tokenizer,
        common_system_message(),
        [{"role": "user", "content": prompt}],
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
    )
    return parse_judge_assessment(
        raw,
        prompt_tokens,
        generated_tokens,
        time.time() - start,
    )
