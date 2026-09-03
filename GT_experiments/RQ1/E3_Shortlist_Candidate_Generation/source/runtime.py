from __future__ import annotations

from game_theory_experiments_v8_evidence_game.runtime import (
    append_jsonl, load_jsonl, proposer_block, split_path, write_json,
)

from . import prompts
from .parsing import generate_adversary as _generate_adversary
from .parsing import generate_verifier as _generate_verifier
from .shortlist import render_candidates, render_current_evidence


def generate_adversary(model, tokenizer, row, action, proposer, candidates, max_tokens):
    prompt = prompts.adversary_prompt(
        action, row["statement"], proposer_block(proposer),
        render_current_evidence(row), render_candidates(candidates),
    )
    return _generate_adversary(model, tokenizer, prompt, action, proposer, candidates, max_tokens)


def generate_verifier(model, tokenizer, row, action, proposer, adversary, candidate, max_tokens):
    prompt = prompts.verifier_prompt(
        action, row["statement"], proposer_block(proposer),
        render_current_evidence(row), candidate, adversary.get("reason", ""),
    )
    return _generate_verifier(model, tokenizer, prompt, adversary, max_tokens)


__all__ = ["append_jsonl", "load_jsonl", "split_path", "write_json", "generate_adversary", "generate_verifier"]

