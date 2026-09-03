"""Generation and serialization helpers for V6.1."""

from __future__ import annotations

from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, split_path, write_json

from . import prompts
from .parsing import generate_adversary as _generate_adversary
from .parsing import generate_arbiter as _generate_arbiter
from .parsing import generate_proposer as _generate_proposer


def role_block(name, role):
    label = common.TARGET_NAMES[role["label"]] if role.get("label") in {0, 1, 2} else "Unparseable"
    evidence = ", ".join(map(str, role.get("evidence", []))) or "none"
    lines = [
        f"[{name}]",
        f"VERDICT: {label}",
        f"EVIDENCE_SENTENCES: [{evidence}]",
    ]
    if name == "Adversary":
        lines.extend([
            f"AUDIT_DECISION: {role.get('audit_decision', 'UNKNOWN')}",
            f"CHALLENGE_TARGET: {role.get('challenge_target', 'NONE')}",
            f"FINDING: {role.get('finding', 'NOT_FOUND')}",
        ])
    lines.append(f"REASON: {role.get('reason', '')}")
    return "\n".join(lines)


def generate_proposer(model, tokenizer, row, view, action, max_tokens):
    prompt = prompts.proposer_prompt(action, row["statement"], view["numbered_text"])
    return _generate_proposer(model, tokenizer, prompt, action, max_tokens)


def generate_adversary(model, tokenizer, row, view, action, proposer, max_tokens):
    prompt = prompts.adversary_prompt(
        action,
        row["statement"],
        view["numbered_text"],
        role_block("Proposer", proposer),
    )
    return _generate_adversary(
        model, tokenizer, prompt, action, proposer, view["indices"], max_tokens
    )


def generate_arbiter(model, tokenizer, row, union, proposer, adversary, max_tokens):
    prompt = prompts.arbiter_prompt(
        row["statement"],
        union["numbered_text"],
        role_block("Proposer", proposer),
        role_block("Adversary", adversary),
    )
    return _generate_arbiter(model, tokenizer, prompt, union["indices"], max_tokens)


__all__ = [
    "append_jsonl", "generate_adversary", "generate_arbiter", "generate_proposer",
    "load_jsonl", "role_block", "split_path", "write_json",
]
