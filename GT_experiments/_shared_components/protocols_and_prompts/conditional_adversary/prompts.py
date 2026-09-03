"""P-conditioned A and order-balanced arbitration prompts."""


A_INSTRUCTIONS = {
    "A-FALSIFY": (
        "Audit whether P's chosen label is contradicted by a decisive fact. "
        "Check negation, attribution, entity, date, quantity, and explicit "
        "exceptions. Do not manufacture disagreement."
    ),
    "A-BOUNDARY": (
        "Audit whether P applied the True/Half-True/False boundary correctly. "
        "Check every claim component, scope words such as all/only/first, "
        "temporal limits, and whether partial support was treated as full support."
    ),
}


def conditional_adversary_prompt(action, statement, evidence, p_block):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Proposer report produced before your audit:
{p_block}

Selected audit strategy: {action}
{A_INSTRUCTIONS[action]}

Read P's exact label, evidence, and reason. Your task is to test that report,
not to disagree by role. If P is adequately supported, output CONFIRM_P and
the same label. Output CORRECT_P only when numbered evidence identifies a
specific error that requires a different three-way label.

Use only numbered evidence. Respond exactly as:
RESPONSE: <CONFIRM_P|CORRECT_P>
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<complete minimal set of indices>]
TARGET_COMPONENT: <specific audited component>
ERROR_TYPE: <CONTRADICTION|BOUNDARY|ATTRIBUTION|DATE_QUANTITY|MISSING_COMPONENT|NONE>
CHANGE_JUSTIFIED: <YES|NO>
CLAIM_COMPONENTS: <semicolon-separated components>
REASON: <one or two evidence-grounded sentences explaining why P is confirmed or corrected>"""


def defense_prompt(statement, evidence, p_block, a_block):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

Original P report:
{p_block}

A's later conditional audit report:
{a_block}

The labels differ. Produce an evidence-grounded defence packet for the
ORIGINAL P report. Do not output a new verdict and do not revise P. Identify
the component supporting P and whether A's cited evidence really requires a
different True/Half-True/False label.

Respond exactly as:
SUPPORTED_COMPONENT: <specific claim component>
SUPPORT_EVIDENCE: [<numbered indices>]
CRITIQUE_OF_A: <specific evidential weakness, or NONE>
UNCERTAINTY: <LOW|HIGH>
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

P was produced first and A then audited P. You do not know the gold answer.
Role, order, confidence, and disagreement are not evidence. Select A only if
its cited correction identifies a concrete error that makes P's label wrong.
Otherwise retain P. Judge only from the numbered evidence.

Respond exactly as:
X_LABEL_SCORE: <0-5>
Y_LABEL_SCORE: <0-5>
ALTERNATIVE_CORRECTION: <YES|NO>
WINNER: <X|Y>
CONFIDENCE: <0-5>
REASON: <one or two evidence-grounded sentences>"""

