from __future__ import annotations


def candidate_prompt(statement: str, evidence: str, proposer_block: str, bond: str) -> str:
    return f"""Claim: {statement}

Complete non-leaking numbered evidence pool:
{evidence}

Earlier Proposer report:
{proposer_block}

Public Proposer confidence commitment: {bond}

Independently audit the Proposer's THREE-WAY LABEL. The commitment changes
the strategic cost of a mistaken challenge, but it is not evidence about the
claim. Assign an evidence-based support score from 0 to 100 to every possible
label. Then give the single label with the highest score and the complete
minimal evidence set that supports it.

If your highest-scoring label differs from P, identify one exact core factual
statement whose error changes the label and cite direct counterevidence. If
your highest-scoring label is the same as P, use NONE and an empty list for
those two fields. Do not output ACCEPT or CHALLENGE: the mechanism computes
that action from your scores and evidence. Do not mention a bond, commitment,
payoff, reward, or incentive in the returned fields.

Return exactly these eight one-line fields, in this order, with no markdown:
TRUE_SUPPORT: <integer 0-100>
HALF_TRUE_SUPPORT: <integer 0-100>
FALSE_SUPPORT: <integer 0-100>
AUDITED_VERDICT: <True|Half-True|False>
TARGET_ATOMIC_FACT: <exact core fact, or NONE>
COUNTEREVIDENCE_SENTENCES: [<numbered indices, or empty>]
EVIDENCE_SENTENCES: [<complete minimal evidence set>]
REASON: <one or two evidence-grounded sentences>"""


def candidate_retry_prompt(original: str, previous: str, reasons: list[str]) -> str:
    return f"""{original}

The previous report was not executable because: {'; '.join(reasons)}.
Previous report:
{previous}

Return only the eight requested fields. AUDITED_VERDICT must be the unique
highest support score. Never output ACCEPT or CHALLENGE."""

