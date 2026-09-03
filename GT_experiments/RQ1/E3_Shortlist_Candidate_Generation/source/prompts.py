"""Candidate-constrained prompts: A may choose one listed ID or PASS."""

from __future__ import annotations


def adversary_prompt(action, statement, proposer_block, current_evidence, candidates):
    if action == "A-COMPLETE":
        task = (
            "Check whether exactly one candidate supplies an essential missing fact or "
            "reasoning link. Do not add merely relevant background."
        )
    elif action == "A-PRUNE":
        task = (
            "Check whether exactly one candidate is unnecessary, irrelevant, or safely "
            "redundant. The remaining P evidence must still justify the full claim."
        )
    else:
        raise KeyError(action)
    return f"""Claim: {statement}

Proposer report:
{proposer_block}

Text of P's current evidence:
{current_evidence}

Frozen candidate shortlist:
{candidates}

Selected audit action: {action}
{task}

You must not invent an evidence index and must not select anything outside the
shortlist. When uncertain, PASS.

Respond with exactly four lines:
DECISION: <PASS|SELECT>
CANDIDATE_ID: <C1|C2|C3|C4|C5|NONE>
ERROR_TYPE: <NONE|MISSING_LINK|IRRELEVANT|REDUNDANT>
REASON: <one short evidence-grounded sentence>"""


def verifier_prompt(action, statement, proposer_block, current_evidence, candidate, reason):
    if action == "A-COMPLETE":
        criterion = (
            "Accept only if the selected sentence adds a fact or link required for a "
            "complete justification and that requirement is missing from P's citations."
        )
    elif action == "A-PRUNE":
        criterion = (
            "Accept only if the selected P citation can be removed while the remaining "
            "citations still completely justify the claim."
        )
    else:
        raise KeyError(action)
    return f"""Claim: {statement}

Proposer report:
{proposer_block}

Text of P's current evidence:
{current_evidence}

Proposed action: {action}
Selected candidate: {candidate['candidate_id']} -> [{candidate['index']}] {candidate['text']}
Audit reason: {reason}

{criterion}
Check only this exact edit. Do not suggest another index.

Respond exactly as:
PROPOSAL_SUPPORTED: <YES|NO>
PROPOSAL_NECESSARY: <YES|NO>
DECISION: <ACCEPT|REJECT>
REASON: <one short sentence>"""

