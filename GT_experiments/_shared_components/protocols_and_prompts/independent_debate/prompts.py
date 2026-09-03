"""Prompts that prevent A from being anchored to, or forced against, P."""

from __future__ import annotations


A_INSTRUCTIONS = {
    "A-FALSIFY": (
        "Independently stress-test the claim. Search for decisive contradiction, "
        "negation, wrong attribution, date, quantity, entity, or exception. Do not "
        "assume the claim is false. If no valid contradiction exists, return the "
        "label best supported by the evidence."
    ),
    "A-BOUNDARY": (
        "Independently inspect whether the claim is wholly true, partly true, or "
        "false. Check every factual component and the True/Half-True/False boundary. "
        "Do not disagree merely because your role is Adversary."
    ),
}


def scout_prompt(statement, evidence):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Describe the reasoning structure without deciding the gold label. This is a
small strategy scout, not a fact-verification answer.

Respond exactly as:
COMPONENT_COUNT: <1-6>
HOP_TYPE: <ONE|MULTI>
BOUNDARY_RISK: <LOW|HIGH>
CONTRADICTION_RISK: <LOW|HIGH>
TEMPORAL_NUMERIC_RISK: <LOW|HIGH>
P_STRATEGY_PRIOR: <P-DECOMPOSE|P-CHAIN>
A_STRATEGY_PRIOR: <A-FALSIFY|A-BOUNDARY>
REASON: <one short sentence>"""


def adversary_prompt(action, statement, evidence):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

You are producing an independent counter-verification report. You cannot see
the Proposer's label, strategy, evidence, or reason.

Selected strategy: {action}
{A_INSTRUCTIONS[action]}

Use only numbered evidence. Respond exactly as:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<complete minimal set of indices>]
CHALLENGE_STATUS: <NO_VALID_CHALLENGE|POTENTIAL_CHALLENGE>
ATTACK_TYPE: <NONE|CONTRADICTION|BOUNDARY|ATTRIBUTION|DATE_QUANTITY|MISSING_COMPONENT>
CLAIM_COMPONENTS: <semicolon-separated components>
REASON: <one or two evidence-grounded sentences>"""


def rebuttal_prompt(statement, evidence, proposer_block, adversary_block):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Your original Proposer report:
{proposer_block}

An independently produced Adversary report:
{adversary_block}

The labels disagree. Respond once to the Adversary. Keep your label if your
evidence remains stronger; revise it if the counter-evidence is decisive.

Respond exactly as:
DECISION: <MAINTAIN|REVISE>
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<complete minimal indices>]
RESPONSE: <one or two evidence-grounded sentences>"""


def judge_prompt(statement, evidence, proposer_block, adversary_block, rebuttal_block):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Proposer report:
{proposer_block}

Independent Adversary report:
{adversary_block}

Proposer rebuttal (NONE means the original labels agreed):
{rebuttal_block}

You cannot see the gold label. Compare the two sides using only evidence. A
role name is not evidence. Prefer the report that covers every claim component,
uses valid decisive citations, and applies the three-way label boundary
correctly. Return a compact final evidence set; remove irrelevant citations.

Respond exactly as:
P_LABEL_SCORE: <0-5>
A_LABEL_SCORE: <0-5>
P_EVIDENCE_SCORE: <0-5>
A_EVIDENCE_SCORE: <0-5>
WINNER: <P|A>
FINAL_VERDICT: <True|Half-True|False>
FINAL_EVIDENCE: [<complete minimal indices>]
EVIDENCE_ACTION: <KEEP_P|KEEP_A|MERGE_PRUNE>
REASON: <one or two evidence-grounded sentences>"""
