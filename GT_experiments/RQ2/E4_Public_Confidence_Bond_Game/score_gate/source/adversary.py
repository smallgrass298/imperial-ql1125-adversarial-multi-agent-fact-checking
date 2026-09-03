from __future__ import annotations

import re
from typing import Iterable

from multiagent import common
from game_theory_experiments_v13_bonded_paj.parsing import _with_retry
from game_theory_experiments_v13_bonded_paj.prompts import BOND_LEAK_RE

from .prompts import candidate_prompt, candidate_retry_prompt


FIELDS = (
    "TRUE_SUPPORT", "HALF_TRUE_SUPPORT", "FALSE_SUPPORT", "AUDITED_VERDICT",
    "TARGET_ATOMIC_FACT", "COUNTEREVIDENCE_SENTENCES", "EVIDENCE_SENTENCES", "REASON",
)


def _field(raw: str, name: str) -> str:
    values = re.findall(rf"^\s*{re.escape(name)}\s*:\s*(.*?)\s*$", raw, re.I | re.M)
    return values[0].strip() if len(values) == 1 else ""


def _score(raw: str, name: str) -> float:
    value = _field(raw, name)
    return float(value) if re.fullmatch(r"\d{1,3}(?:\.\d+)?", value) else -1.0


def _indices(value: str) -> list[int]:
    return sorted({int(number) for number in re.findall(r"\d+", value)})


def parse_candidate(raw: str, proposer: dict, visible_indices: Iterable[int], bond: str) -> dict:
    scores = {
        0: _score(raw, "TRUE_SUPPORT"),
        1: _score(raw, "HALF_TRUE_SUPPORT"),
        2: _score(raw, "FALSE_SUPPORT"),
    }
    label = common.parse_label(
        f"VERDICT: {_field(raw, 'AUDITED_VERDICT')}", scan_from_end=False
    )
    target = _field(raw, "TARGET_ATOMIC_FACT")
    counter = _indices(_field(raw, "COUNTEREVIDENCE_SENTENCES"))
    evidence = _indices(_field(raw, "EVIDENCE_SENTENCES"))
    reason = _field(raw, "REASON")
    visible = {int(index) for index in visible_indices}
    p_label = int(proposer.get("label", -1))
    reasons: list[str] = []
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    line_names = [line.split(":", 1)[0].strip().upper() for line in lines if ":" in line]
    if len(lines) != 8 or line_names != list(FIELDS):
        reasons.append("expected exactly eight ordered fields")
    if BOND_LEAK_RE.search(raw):
        reasons.append("report leaks strategic commitment to Judge")
    if any(value < 0.0 or value > 100.0 for value in scores.values()):
        reasons.append("support score outside 0-100")
    if label not in {0, 1, 2}:
        reasons.append("invalid audited verdict")
    highest = max(scores.values())
    winners = [key for key, value in scores.items() if value == highest]
    if len(winners) != 1 or label not in winners:
        reasons.append("audited verdict is not the unique highest support score")
    if not evidence:
        reasons.append("complete evidence set is empty")
    if (set(evidence) | set(counter)) - visible:
        reasons.append("report cites non-visible evidence")
    if label in {0, 1, 2} and label != p_label:
        if target.upper() in {"", "NONE", "CLAIM", "LABEL"} or len(target) < 8:
            reasons.append("different label lacks an exact atomic target")
        if not counter:
            reasons.append("different label lacks direct counterevidence")
        if set(counter) - set(evidence):
            reasons.append("counterevidence is absent from complete evidence set")
    # A may audit a particular factual component even when its final label
    # agrees with P.  That is a valid non-actionable audit, not a protocol
    # contradiction.  The deterministic gate below still requires a
    # different label before it can ever produce CHALLENGE.
    if len(reason) < 10:
        reasons.append("reason is missing or too short")
    valid = not reasons
    p_support = scores.get(p_label, -1.0)
    candidate_support = scores.get(label, -1.0)
    return {
        "role": "AdversaryCandidate",
        "strategy": "INDEPENDENT_SCORE_AUDIT",
        "bond_observed": bond,
        "raw_output": raw,
        "support_scores": {
            "True": scores[0], "Half-True": scores[1], "False": scores[2]
        },
        "label": label,
        "evidence": evidence,
        "target_atomic_fact": target,
        "decisive_evidence": counter,
        "counterevidence": counter,
        "reason": reason[:500],
        "candidate_support": candidate_support,
        "p_label_support": p_support,
        "support_gap": candidate_support - p_support,
        "parsed_ok": valid,
        "protocol_valid": valid,
        "citations_valid": not bool((set(evidence) | set(counter)) - visible),
        "protocol_failure_reasons": reasons,
    }


def generate_candidate(model, tokenizer, statement: str, evidence: str, proposer_block: str,
                       bond: str, proposer: dict, visible_indices: Iterable[int], seed: int) -> dict:
    prompt = candidate_prompt(statement, evidence, proposer_block, bond)
    return _with_retry(
        model, tokenizer, prompt,
        lambda raw: parse_candidate(raw, proposer, visible_indices, bond),
        candidate_retry_prompt, seed, 260, 220,
        "You are a precise independent evidence-grounded adversarial auditor.",
    )
