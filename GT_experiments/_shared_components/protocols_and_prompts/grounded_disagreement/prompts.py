"""Symmetric, label-preserving disagreement prompts for V11.3."""


def defense_prompt(statement, evidence, p_block, a_block):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Original independent report P:
{p_block}

Original independent report A:
{a_block}

The original labels differ. Produce an evidence-grounded defence packet for
the ORIGINAL P report. Do not output a new verdict, and do not say MAINTAIN or
REVISE. A confident writing style or a concession is not evidence. Identify
exactly which claim component supports original P and whether A's cited
evidence actually establishes a different three-way label.

Respond exactly as:
SUPPORTED_COMPONENT: <specific claim component>
SUPPORT_EVIDENCE: [<numbered indices>]
CRITIQUE_OF_A: <specific evidential weakness, or NONE>
UNCERTAINTY: <LOW|HIGH>
REASON: <one or two evidence-grounded sentences>"""


def challenge_prompt(statement, evidence, p_block, a_block):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Original independent report P:
{p_block}

Original independent report A:
{a_block}

The original labels differ. Produce a correction certificate for the ORIGINAL
A report. Do not output a new verdict. A can overturn original P only by naming
a specific error and citing evidence that makes P's three-way label wrong. If
the evidence does not establish such an error, say CHANGE_JUSTIFIED: NO.

Respond exactly as:
TARGET_COMPONENT: <specific disputed claim component>
ERROR_TYPE: <CONTRADICTION|BOUNDARY|ATTRIBUTION|DATE_QUANTITY|MISSING_COMPONENT|NONE>
CONTRADICTING_EVIDENCE: [<numbered indices, or empty>]
CHANGE_JUSTIFIED: <YES|NO>
REASON: <one or two evidence-grounded sentences>"""


def arbiter_prompt(
    statement,
    evidence,
    x_block,
    y_block,
    x_packet,
    y_packet,
    base_side,
    alternative_side,
):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Candidate X:
{x_block}

Candidate X supporting packet:
{x_packet}

Candidate Y:
{y_block}

Candidate Y supporting packet:
{y_packet}

BASE_SIDE: {base_side}
ALTERNATIVE_SIDE: {alternative_side}

The candidates were produced independently and disagree on the label. You do
not know any gold answer. Decide from the cited evidence, not role names,
position, confidence, or a later concession. Most disagreement is not enough
to prove a correction: select the alternative only when a specific cited fact
shows that the base label is wrong under the True/Half-True/False boundary.

Respond exactly as:
X_LABEL_SCORE: <0-5>
Y_LABEL_SCORE: <0-5>
ALTERNATIVE_CORRECTION: <YES|NO>
WINNER: <X|Y>
CONFIDENCE: <0-5>
REASON: <one or two evidence-grounded sentences>"""

