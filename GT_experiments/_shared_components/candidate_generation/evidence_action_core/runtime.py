"""V8 generation wrappers and serialisation helpers."""

from __future__ import annotations

from multiagent import common
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, split_path, write_json

from . import prompts
from .parsing import generate_adversary as _generate_adversary
from .parsing import generate_arbiter as _generate_arbiter


def proposer_block(role):
    label = common.TARGET_NAMES[role["label"]] if role.get("label") in {0, 1, 2} else "Unparseable"
    evidence = ", ".join(map(str, role.get("evidence", []))) or "none"
    return "\n".join([
        "[Proposer]", f"VERDICT: {label}", f"EVIDENCE_SENTENCES: [{evidence}]",
        f"CLAIM_COMPONENTS: {role.get('claim_components', '')}",
        f"EVIDENCE_LINKS: {role.get('evidence_links', '')}",
        f"REASON: {role.get('reason', '')}",
    ])


def adversary_block(role):
    label = common.TARGET_NAMES[role["label"]] if role.get("label") in {0, 1, 2} else "Unparseable"
    def values(key):
        return ", ".join(map(str, role.get(key, [])))
    return "\n".join([
        "[Adversary]", f"AUDIT_DECISION: {role.get('audit_decision', 'UNKNOWN')}",
        f"PROPOSED_VERDICT: {label}", f"SUPPORT_EVIDENCE: [{values('support_evidence')}]",
        f"ADD_EVIDENCE: [{values('add_evidence')}]",
        f"REMOVE_EVIDENCE: [{values('remove_evidence')}]",
        f"TARGET: {role.get('target', '')}", f"REASON: {role.get('reason', '')}",
    ])


def generate_adversary(model, tokenizer, row, evidence_board, action, proposer, max_tokens):
    return _generate_adversary(
        model, tokenizer,
        prompts.adversary_prompt(action, row["statement"], evidence_board["numbered_text"], proposer_block(proposer)),
        action, proposer, evidence_board["indices"], max_tokens,
    )


def generate_arbiter(model, tokenizer, row, evidence_board, action, proposer, adversary, max_tokens):
    return _generate_arbiter(
        model, tokenizer,
        prompts.arbiter_prompt(
            action, row["statement"], evidence_board["numbered_text"],
            proposer_block(proposer), adversary_block(adversary),
        ),
        adversary, max_tokens,
    )


__all__ = [
    "append_jsonl", "load_jsonl", "split_path", "write_json",
    "generate_adversary", "generate_arbiter", "proposer_block", "adversary_block",
]

