"""Minimal conditional-A protocol with no redundant decision fields."""


A_INSTRUCTIONS = {
    "A-FALSIFY": (
        "Check whether decisive evidence contradicts P's label through negation, "
        "wrong attribution/entity, date, quantity, or an explicit exception."
    ),
    "A-BOUNDARY": (
        "Check whether P applied the True/Half-True/False boundary correctly, "
        "including every claim component, scope word, and temporal condition."
    ),
}


def adversary_prompt(action, statement, evidence, p_block):
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

P report to audit:
{p_block}

Audit mode: {action}
{A_INSTRUCTIONS[action]}

Return your evidence-based audited verdict. Do not output CONFIRM, CORRECT,
CHANGE_JUSTIFIED, or another separate decision: the program will compare your
audited verdict with P's verdict. If the label stays the same, use
LABEL_CHANGING_ERROR_TYPE: NONE even if P's wording could be improved. Use a
specific non-NONE error only when the evidence requires a different label.
Adversarial auditing means testing P carefully, not forcing disagreement.

Respond exactly as:
AUDITED_VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<complete minimal set of numbered indices>]
LABEL_CHANGING_ERROR_TYPE: <NONE|CONTRADICTION|BOUNDARY|ATTRIBUTION|DATE_QUANTITY|MISSING_COMPONENT>
REASON: <one or two evidence-grounded sentences>"""


def retry_prompt(original_prompt, previous_output, reasons):
    reason_text = ", ".join(reasons)
    return f"""{original_prompt}

Your previous output could not be executed because: {reason_text}.

Previous output:
{previous_output}

Audit again and return exactly the four requested fields. Use only visible
numbered evidence. Remember: the program derives confirmation/correction from
whether AUDITED_VERDICT equals P's verdict. Do not add a separate decision."""

