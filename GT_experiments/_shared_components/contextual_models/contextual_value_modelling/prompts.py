"""V7 strategy prompts with separate label and evidence commitments."""

from __future__ import annotations


P_ACTIONS = {
    "P-DECOMPOSE": (
        "Split the claim into atomic factual components. Verify every component "
        "against the complete evidence board, then combine the component results. "
        "Return every sentence needed for a complete final justification."
    ),
    "P-CHAIN": (
        "Build an explicit multi-hop evidence chain. Identify how entities, dates, "
        "or events connect across sentences. Use this procedure even if the final "
        "chain has one hop, and return the complete minimal supporting chain."
    ),
    "P-FALSIFY": (
        "Actively try to disprove the claim before accepting it. Check negation, "
        "attribution, dates, quantities, exceptions, and True/Half-True boundaries. "
        "After the stress test, return the complete evidence for the chosen label."
    ),
}

A_ACTIONS = {
    "A-LABEL": (
        "Audit only the verdict. Look for a decisive contradiction or an uncovered "
        "claim component that changes the three-way label. Do not propose an "
        "evidence-only edit under this action."
    ),
    "A-EVIDENCE": (
        "Keep the Proposer's verdict and audit only its cited evidence. Add missing "
        "chain links and remove irrelevant citations. Do not change the label under "
        "this action."
    ),
}


def proposer_prompt(action, statement, evidence_view):
    if action not in P_ACTIONS:
        raise KeyError(action)
    return f"""Claim: {statement}

Complete non-leaking evidence board:
{evidence_view}

Selected Proposer action: {action}
{P_ACTIONS[action]}

Use only the numbered evidence. Respond exactly as:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<complete minimal set of indices>]
CLAIM_COMPONENTS: <semicolon-separated factual components>
EVIDENCE_LINKS: <brief mapping from each component to evidence indices>
REASON: <one or two evidence-grounded sentences>"""


def adversary_prompt(action, statement, evidence_view, proposer_block):
    if action not in A_ACTIONS:
        raise KeyError(action)
    fixed_rules = (
        "For A-LABEL: LABEL_DECISION must be CHANGE, PROPOSED_VERDICT must differ "
        "from P, and AUDIT_EVIDENCE must support the replacement verdict; otherwise "
        "return LABEL_DECISION: KEEP and EVIDENCE_DECISION: KEEP.\n"
        "For A-EVIDENCE: LABEL_DECISION must be KEEP, PROPOSED_VERDICT must equal P, "
        "and give explicit additions/removals only when they improve completeness or precision."
    )
    return f"""Claim: {statement}

Proposer's public report:
{proposer_block}

Independently ranked audit evidence view:
{evidence_view}

Selected Adversary action: {action}
{A_ACTIONS[action]}

{fixed_rules}

Respond exactly as:
LABEL_DECISION: <KEEP|CHANGE>
PROPOSED_VERDICT: <True|Half-True|False>
EVIDENCE_DECISION: <KEEP|EDIT>
AUDIT_EVIDENCE: [<indices directly supporting the audit finding>]
ADD_EVIDENCE: [<indices to add to P, or empty>]
REMOVE_EVIDENCE: [<indices to remove from P, or empty>]
ERROR_TYPE: <NONE|LABEL_CONTRADICTION|LABEL_BOUNDARY|MISSING_LINK|IRRELEVANT_CITATION>
TARGET_COMPONENT: <specific component or NONE>
REASON: <one or two evidence-grounded sentences>"""


def arbiter_prompt(statement, evidence_board, proposer_block, adversary_block):
    return f"""Claim: {statement}

Public evidence board:
{evidence_board}

Proposer report:
{proposer_block}

Adversary audit proposal:
{adversary_block}

You are a non-strategic mechanism and cannot see gold information. Decide the
label source and evidence construction separately. A correct P label may be
kept while useful A evidence edits are adopted. Do not invent evidence indices.

Respond exactly as:
P_LABEL_VALID: <YES|NO>
A_LABEL_CHANGE_VALID: <YES|NO>
LABEL_SOURCE: <P|A>
FINAL_VERDICT: <True|Half-True|False>
EVIDENCE_ACTION: <KEEP_P|USE_A_EDIT|MERGE_AND_PRUNE>
FINAL_EVIDENCE: [<complete minimal evidence indices>]
EVIDENCE_COMPLETE: <YES|NO>
REASON: <one or two evidence-grounded sentences>"""

