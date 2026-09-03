"""Action-specific V8 prompts: propose one edit, then verify that edit."""

from __future__ import annotations


A_INSTRUCTIONS = {
    "A-LABEL": (
        "Audit only the three-way label. Propose a different label only when a "
        "specific numbered sentence gives decisive contradiction or boundary evidence. "
        "Do not add or remove P's final evidence under this action."
    ),
    "A-COMPLETE": (
        "Keep P's label and every existing citation. Propose only missing evidence "
        "sentences that are necessary to complete P's justification. Never remove evidence."
    ),
    "A-PRUNE": (
        "Keep P's label and add nothing. Propose only P citations that are irrelevant "
        "or redundant and can be removed without breaking the justification."
    ),
}


def adversary_prompt(action, statement, evidence_board, proposer_block):
    if action not in A_INSTRUCTIONS:
        raise KeyError(action)
    return f"""Claim: {statement}

Proposer report:
{proposer_block}

Complete numbered evidence board (no gold label or gold evidence is shown):
{evidence_board}

Selected audit action: {action}
{A_INSTRUCTIONS[action]}

If there is no safe, specific correction, return AUDIT_DECISION: PASS.
Respond exactly as:
AUDIT_DECISION: <PASS|PROPOSE>
PROPOSED_VERDICT: <True|Half-True|False>
SUPPORT_EVIDENCE: [<indices that prove this audit decision>]
ADD_EVIDENCE: [<indices, or empty>]
REMOVE_EVIDENCE: [<indices, or empty>]
TARGET: <the exact label boundary, missing link, or unnecessary citation>
REASON: <one short evidence-grounded explanation>"""


def arbiter_prompt(action, statement, evidence_board, proposer_block, adversary_block):
    return f"""Claim: {statement}

Complete numbered evidence board (no gold information is shown):
{evidence_board}

Proposer report:
{proposer_block}

One {action} audit proposal:
{adversary_block}

Check only whether this exact proposed edit is supported and safe. Do not write a new
answer, do not invent another edit, and do not use outside knowledge.

Respond exactly as:
PROPOSAL_SUPPORTED: <YES|NO>
PROPOSAL_NECESSARY: <YES|NO>
DECISION: <ACCEPT|REJECT>
REASON: <one short evidence-grounded explanation>"""

