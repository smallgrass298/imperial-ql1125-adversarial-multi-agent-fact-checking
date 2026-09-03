"""Prompts whose actions correspond to evidence-game moves, not writing styles."""

from __future__ import annotations


P_ACTIONS = {
    "P-DIRECT": (
        "Apply the standard balanced fact-checking procedure: read the complete "
        "evidence board, choose the best three-way label, and cite every sentence "
        "needed to justify it. Do not omit evidence merely to make the report short."
    ),
    "P-COVERAGE": (
        "Split the claim into atomic factual parts and build a complete evidence "
        "chain covering every verdict-relevant part before assigning the label. "
        "Include all required links, but avoid unrelated sentences."
    ),
    "P-BOUNDARY": (
        "Stress-test the closest label boundary, especially True versus Half-True "
        "and Half-True versus False, then submit the complete evidence required for "
        "the chosen label, not only the sentence that triggered the boundary check."
    ),
}

A_ACTIONS = {
    "A-LABEL": (
        "Audit the label boundary. Identify the precise component that would move "
        "the verdict to an adjacent class. Challenge only when the alternative is "
        "supported by your private evidence view."
    ),
    "A-COUNTER": (
        "Search for a decisive contradiction, exception, attribution error, or "
        "date/number mismatch that defeats the Proposer's central assertion."
    ),
    "A-MISSING": (
        "Audit evidence completeness. Find a missing chain link or unsupported "
        "claim component. Compare P's cited indices with the claim components. Use "
        "REPAIR when the label stays the same but evidence becomes more complete; "
        "use CHALLENGE only when the supported label changes."
    ),
}


def proposer_prompt(action, statement, evidence_view):
    if action not in P_ACTIONS:
        raise KeyError(action)
    return f"""Claim: {statement}

Your complete non-leaking evidence board:
{evidence_view}

Strategic action: {action}
{P_ACTIONS[action]}

You do not know which audit action the Adversary will take. Use no information
outside the numbered evidence. Respond exactly as:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<all and only indices needed for a complete justification>]
CLAIM_COMPONENTS: <semicolon-separated factual parts>
REASON: <one or two evidence-grounded sentences>"""


def adversary_prompt(action, statement, evidence_view, proposer_block):
    if action not in A_ACTIONS:
        raise KeyError(action)
    return f"""Claim: {statement}

Proposer's public report:
{proposer_block}

Your independently retrieved audit evidence view:
{evidence_view}

Selected audit action: {action}
{A_ACTIONS[action]}

Respond exactly as:
AUDIT_DECISION: <ACCEPT|CHALLENGE|REPAIR>
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<indices supporting the audit result>]
CHALLENGE_TARGET: <specific claim component or NONE>
FINDING: <SUPPORTED|CONTRADICTED|PARTIAL|MISSING|NOT_FOUND>
REASON: <one or two evidence-grounded sentences>

ACCEPT must preserve P's label. CHALLENGE must use a different label and concrete
counterevidence. REPAIR preserves P's label but changes or completes its evidence."""


def arbiter_prompt(statement, union_evidence, proposer_block, adversary_block):
    return f"""Claim: {statement}

Public evidence board (union of the two private retrieval views):
{union_evidence}

Proposer contribution:
{proposer_block}

Adversary audit:
{adversary_block}

You are the evidence-commitment mechanism, not a strategic player. Check the
submitted evidence and audit record. Do not use gold labels, role confidence, or
outside knowledge. Decide whether A exposed a real error or a useful evidence
repair. If neither report is sufficient, produce a mechanism verdict from the
public evidence board.

Respond exactly as:
P_REPORT_VALID: <YES|NO>
A_AUDIT_VALID: <YES|NO>
ADOPT_SOURCE: <P|A|J>
FINAL_VERDICT: <True|Half-True|False>
FINAL_EVIDENCE: [<smallest complete evidence set>]
EVIDENCE_COMPLETE: <YES|NO>
REASON: <one or two evidence-grounded sentences>"""
