"""V5 generation, formatting, and JSON helpers."""

from __future__ import annotations

import json
from pathlib import Path

from multiagent import common
from game_theory_experiments_v4.runtime import (
    append_jsonl,
    load_jsonl,
    split_path,
    write_json,
)

from . import prompts
from .parsing import (
    generate_blind_verdict as _generate_blind,
    generate_pair_assessment as _generate_pair,
    generate_role,
    parse_adversary_protocol,
)


def role_block(tag, role):
    label = (
        common.TARGET_NAMES[role["label"]]
        if role.get("label") in {0, 1, 2}
        else "Unparseable"
    )
    evidence = ", ".join(str(i) for i in role.get("evidence", [])) or "none"
    lines = [
        f"[{tag}]",
        f"VERDICT: {label}",
        f"EVIDENCE_SENTENCES: [{evidence}]",
    ]
    if tag == "Adversary":
        for key, name in (
            ("action", "DECISION"),
            ("proposer_error_found", "PROPOSER_ERROR_FOUND"),
            ("error_type", "ERROR_TYPE"),
            ("checked_component", "CHECKED_COMPONENT"),
        ):
            if role.get(key):
                lines.append(f"{name}: {role[key]}")
    lines.append(f"REASON: {role.get('reason', '')}")
    return "\n".join(lines)


def blind_block(blind):
    label = (
        common.TARGET_NAMES[blind["label"]]
        if blind.get("label") in {0, 1, 2}
        else "Unparseable"
    )
    evidence = ", ".join(str(i) for i in blind.get("evidence", [])) or "none"
    return (
        "[BlindVerifier]\n"
        f"VERDICT: {label}\n"
        f"EVIDENCE_SENTENCES: [{evidence}]\n"
        f"REASON: {blind.get('reason', '')}"
    )


def generate_proposer(model, tokenizer, row, strategy, max_tokens):
    prompt = prompts.proposer_prompt(
        strategy, row["statement"], row["numbered_ruling"]
    )
    return generate_role(
        model, tokenizer, prompt, "Proposer", strategy, max_tokens
    )


def generate_adversary(model, tokenizer, row, proposer, strategy, max_tokens):
    prompt = prompts.adversary_prompt(
        strategy,
        row["statement"],
        row["numbered_ruling"],
        role_block("Proposer", proposer),
    )
    role = generate_role(
        model, tokenizer, prompt, "Adversary", strategy, max_tokens
    )
    return parse_adversary_protocol(role, proposer["label"])


def generate_blind_judge(model, tokenizer, row, max_tokens):
    prompt = prompts.blind_judge_prompt(
        row["statement"], row["numbered_ruling"]
    )
    return _generate_blind(model, tokenizer, prompt, max_tokens)


def generate_pair_judge(
    model, tokenizer, row, proposer, adversary, blind, max_tokens
):
    prompt = prompts.pair_judge_prompt(
        row["statement"],
        row["numbered_ruling"],
        role_block("Proposer", proposer),
        role_block("Adversary", adversary),
        blind_block(blind),
    )
    return _generate_pair(model, tokenizer, prompt, max_tokens)


def stable_json(value):
    return json.dumps(common.to_native(value), sort_keys=True, ensure_ascii=False)


__all__ = [
    "append_jsonl",
    "generate_adversary",
    "generate_blind_judge",
    "generate_pair_judge",
    "generate_proposer",
    "load_jsonl",
    "split_path",
    "stable_json",
    "write_json",
]
