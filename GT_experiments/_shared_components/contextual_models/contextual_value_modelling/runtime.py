"""V7 generation and serialization helpers."""

from __future__ import annotations

from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, split_path, write_json

from . import prompts
from .parsing import (
    generate_adversary as _generate_adversary,
    generate_arbiter as _generate_arbiter,
    generate_proposer as _generate_proposer,
)


def proposer_block(role):
    label = common.TARGET_NAMES[role["label"]] if role.get("label") in {0, 1, 2} else "Unparseable"
    evidence = ", ".join(map(str, role.get("evidence", []))) or "none"
    return "\n".join([
        "[Proposer]",
        f"VERDICT: {label}",
        f"EVIDENCE_SENTENCES: [{evidence}]",
        f"CLAIM_COMPONENTS: {role.get('claim_components', '')}",
        f"EVIDENCE_LINKS: {role.get('evidence_links', '')}",
        f"REASON: {role.get('reason', '')}",
    ])


def adversary_block(role):
    label = common.TARGET_NAMES[role["label"]] if role.get("label") in {0, 1, 2} else "Unparseable"
    def indices(name):
        return ", ".join(map(str, role.get(name, []))) or ""
    return "\n".join([
        "[Adversary]",
        f"LABEL_DECISION: {role.get('label_decision', 'UNKNOWN')}",
        f"PROPOSED_VERDICT: {label}",
        f"EVIDENCE_DECISION: {role.get('evidence_decision', 'UNKNOWN')}",
        f"AUDIT_EVIDENCE: [{indices('audit_evidence')}]",
        f"ADD_EVIDENCE: [{indices('add_evidence')}]",
        f"REMOVE_EVIDENCE: [{indices('remove_evidence')}]",
        f"ERROR_TYPE: {role.get('error_type', 'NONE')}",
        f"TARGET_COMPONENT: {role.get('target_component', 'NONE')}",
        f"REASON: {role.get('reason', '')}",
    ])


def generate_proposer(model, tokenizer, row, view, action, max_tokens):
    return _generate_proposer(
        model,
        tokenizer,
        prompts.proposer_prompt(action, row["statement"], view["numbered_text"]),
        action,
        max_tokens,
    )


def generate_adversary(model, tokenizer, row, view, action, proposer, max_tokens):
    return _generate_adversary(
        model,
        tokenizer,
        prompts.adversary_prompt(
            action, row["statement"], view["numbered_text"], proposer_block(proposer)
        ),
        action,
        proposer,
        view["indices"],
        max_tokens,
    )


def generate_arbiter(model, tokenizer, row, union, proposer, adversary, max_tokens):
    return _generate_arbiter(
        model,
        tokenizer,
        prompts.arbiter_prompt(
            row["statement"], union["numbered_text"],
            proposer_block(proposer), adversary_block(adversary),
        ),
        proposer,
        adversary,
        union["indices"],
        max_tokens,
    )


__all__ = [
    "append_jsonl", "load_jsonl", "split_path", "write_json",
    "generate_proposer", "generate_adversary", "generate_arbiter",
]

