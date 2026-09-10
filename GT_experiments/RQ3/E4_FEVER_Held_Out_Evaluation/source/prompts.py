from __future__ import annotations

import hashlib

SYSTEM_MSG = (
    "You are an evidence-grounded fact checker. Use only the numbered evidence "
    "and follow the requested output format exactly."
)

REPORT_FORMAT = (
    "Return exactly these three lines with no markdown:\n"
    "VERDICT: <SUPPORTS|REFUTES>\n"
    "EVIDENCE_SENTENCES: [<numbered indices>]\n"
    "REASON: <one or two evidence-grounded sentences>"
)


def proposer_prompt(action: str, statement: str, evidence: str) -> str:
    if action == "P-DIRECT":
        return f"""Claim: {statement}

Numbered evidence board:
{evidence}

Assess whether the complete claim is supported or refuted. Check names, dates,
quantities, negation and attribution. Use the smallest complete evidence set.

{REPORT_FORMAT}"""
    if action != "P-DECOMPOSE":
        raise ValueError(f"unknown P action {action!r}")
    return f"""Claim: {statement}

Evidence sentences:
{evidence}

Check this claim component by component. First identify its independently
checkable factual parts. Verify every part against the numbered evidence, then
give one overall verdict. Choose SUPPORTS only when the complete claim follows
from the evidence; otherwise choose REFUTES.

{REPORT_FORMAT}"""


def proposer_retry_prompt(original: str, previous: str) -> str:
    return f"""{original}

Your previous answer could not be parsed:
{previous}

Return only the requested three lines."""


def report_block(tag: str, report: dict) -> str:
    names = ("SUPPORTS", "REFUTES")
    label = names[int(report["label"])] if report.get("label") in {0, 1} else "Unparseable"
    evidence = ", ".join(str(value) for value in report.get("evidence", []))
    return (
        f"[{tag}]\nVERDICT: {label}\nEVIDENCE_SENTENCES: [{evidence}]\n"
        f"REASON: {report.get('reason', '')}"
    )


def adversary_prompt(action: str, statement: str, evidence: str, p_block: str) -> str:
    common = f"""Claim: {statement}

Complete non-leaking numbered evidence pool:
{evidence}

Public Proposer report:
{p_block}

You are the adversarial auditor. The Proposer report is public and must be
checked against the evidence. Gold labels are unavailable.
"""
    if action == "A-LABEL-CHALLENGE":
        return common + """
Test whether the Proposer's LABEL is wrong. Search for a concrete
core factual error or label-boundary error. Propose a different label only if
numbered counterevidence changes the overall label; otherwise output NO_CHANGE.

Return exactly these six lines with no markdown:
ACTION: <LABEL_CHALLENGE|NO_CHANGE>
VERDICT: <SUPPORTS|REFUTES>
EVIDENCE_SENTENCES: [<complete evidence set>]
TARGET_ATOMIC_FACT: <exact challenged fact, or NONE>
COUNTEREVIDENCE_SENTENCES: [<indices, or empty>]
REASON: <one or two evidence-grounded sentences>"""
    if action == "A-EVIDENCE-CHALLENGE":
        return common + """
Keep the Proposer's label fixed. Audit only whether its cited evidence is
faithful, sufficient and non-redundant. Propose a revised evidence set only
when adding/removing citations improves support for that same label; otherwise
output NO_CHANGE. Never change the label.

Return exactly these six lines with no markdown:
ACTION: <EVIDENCE_CHALLENGE|NO_CHANGE>
VERDICT: <the unchanged Proposer verdict>
EVIDENCE_SENTENCES: [<revised complete evidence set>]
ADDED_SENTENCES: [<indices, or empty>]
REMOVED_SENTENCES: [<indices, or empty>]
REASON: <one or two evidence-grounded sentences>"""
    raise ValueError(f"unknown active A action {action!r}")


def adversary_retry_prompt(original: str, previous: str, reasons: list[str]) -> str:
    return f"""{original}

The previous report was not executable because: {'; '.join(reasons)}.
Previous report:
{previous}

Return only the requested six lines."""


def judge_prompt(
    statement: str,
    evidence: str,
    claim_key: str,
    proposer: dict,
    adversary: dict,
) -> tuple[str, str, str]:
    # Deterministic anonymous order prevents a fixed position preference.
    p_first = int(hashlib.sha256(str(claim_key).encode()).hexdigest()[:8], 16) % 2 == 0
    x_side, y_side = ("P", "A") if p_first else ("A", "P")
    reports = {
        "P": report_block("Candidate", proposer),
        "A": report_block("Candidate", adversary),
    }
    prompt = f"""Claim: {statement}

Complete non-leaking numbered evidence pool:
{evidence}

Candidate X:
{reports[x_side]}

Candidate Y:
{reports[y_side]}

You are the single anonymous Judge. Score both candidates only from the claim
and numbered evidence. Do not create a third answer. D=direct support,
C=coverage, E=citation faithfulness, K=core-fact correctness, H=unsupported
harm/risk. Each dimension is 0-5. Choose the better executable candidate.

Return exactly these three lines with no markdown:
X_SCORES: D=<0-5>, C=<0-5>, E=<0-5>, K=<0-5>, H=<0-5>
Y_SCORES: D=<0-5>, C=<0-5>, E=<0-5>, K=<0-5>, H=<0-5>
DECISION: <X|Y>"""
    return prompt, x_side, y_side


def reordered_evidence(numbered: str, claim_key: str, mode: str) -> str:
    """Optional information-view control; sentence IDs and content are unchanged."""
    if mode == "original":
        return numbered
    if mode != "stable_permuted":
        raise ValueError(f"unknown A evidence view {mode!r}")
    lines = [line for line in numbered.splitlines() if line.strip()]
    return "\n".join(sorted(
        lines,
        key=lambda line: hashlib.sha256(f"{claim_key}:{line}".encode()).hexdigest(),
    ))
