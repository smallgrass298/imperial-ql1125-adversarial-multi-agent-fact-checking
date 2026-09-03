"""Shared generation and serialisation helpers for V4."""

from __future__ import annotations

import json
from pathlib import Path

from multiagent import common

from . import prompts
from .parsing import (
    generate_judge_assessment,
    generate_role,
    parse_adversary_protocol,
)


def split_path(repo_root, split):
    return Path(repo_root) / "data" / f"politihop_{split}.tsv"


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
        for key, output_name in (
            ("action", "DECISION"),
            ("proposer_error_found", "PROPOSER_ERROR_FOUND"),
            ("error_type", "ERROR_TYPE"),
            ("checked_component", "CHECKED_COMPONENT"),
        ):
            if role.get(key):
                lines.append(f"{output_name}: {role[key]}")
    lines.append(f"REASON: {role.get('reason', '')}")
    return "\n".join(lines)


def generate_proposer(model, tokenizer, row, strategy, max_tokens):
    prompt = prompts.proposer_prompt(
        strategy, row["statement"], row["numbered_ruling"]
    )
    return generate_role(
        model, tokenizer, prompt, "Proposer", strategy, max_tokens
    )


def generate_adversary(
    model, tokenizer, row, proposer, strategy, max_tokens
):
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


def generate_judge(model, tokenizer, row, proposer, adversary, max_tokens):
    prompt = prompts.judge_prompt(
        row["statement"],
        row["numbered_ruling"],
        role_block("Proposer", proposer),
        role_block("Adversary", adversary),
    )
    return generate_judge_assessment(model, tokenizer, prompt, max_tokens)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            common.to_native(value), indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                common.to_native(value), ensure_ascii=False
            )
            + "\n"
        )


def load_jsonl(path):
    values = []
    path = Path(path)
    if not path.exists():
        return values
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}:{line_number}"
                ) from exc
    return values
