"""Functionally separated factual and boundary audit prompts."""


def adversary_prompt(action, statement, evidence, p_block):
    if action == "A-FALSIFY":
        task = """You are the DIRECT FACT COUNTEREVIDENCE auditor. Audit only atomic
factual conflicts: negation, wrong entity or attribution, wrong date/number, or
an explicit factual exception. Search for a numbered sentence that directly
conflicts with a material fact in P's report. Do not change the label merely
because support is incomplete, the claim has several components, or a
True/Half-True boundary is debatable; those belong to the other strategy.

AUDIT_TARGET must quote or identify the exact factual unit tested.
COMPONENT_LEDGER must be NOT_APPLICABLE. A changed label may use only
CONTRADICTION, ATTRIBUTION, or DATE_QUANTITY."""
    elif action == "A-BOUNDARY":
        task = """You are the CLAIM COMPOSITION AND BOUNDARY auditor. Split the claim
into material components and assign each one SUPPORTED, CONTRADICTED, or
NOT_ESTABLISHED using numbered evidence. Audit scope words (all, only, first,
always), omissions, temporal limits, and whether partial support was treated as
full support. Do not change the label solely for a single direct entity/date/
number contradiction; that belongs to the other strategy.

COMPONENT_LEDGER must contain the component-status ledger. AUDIT_TARGET should
identify the decisive component, scope word, or missing component. A changed
label may use only BOUNDARY or MISSING_COMPONENT."""
    else:
        raise ValueError(f"Unknown typed A strategy {action}")
    return f"""Claim: {statement}

Complete non-leaking evidence pool:
{evidence}

P report to audit:
{p_block}

Selected typed audit strategy: {action}
{task}

Return an independent evidence-based audited verdict. The program derives
CONFIRM_P when your verdict equals P's verdict and CORRECT_P when it differs.
Do not output a separate response or change-justified decision. If the audited
label remains the same, use LABEL_CHANGING_ERROR_TYPE: NONE.

Respond exactly as:
AUDITED_VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<complete minimal set of numbered indices>]
LABEL_CHANGING_ERROR_TYPE: <NONE|CONTRADICTION|ATTRIBUTION|DATE_QUANTITY|BOUNDARY|MISSING_COMPONENT>
AUDIT_TARGET: <specific atomic fact/component/scope, or NONE>
COMPONENT_LEDGER: <component = SUPPORTED|CONTRADICTED|NOT_ESTABLISHED; ... or NOT_APPLICABLE>
REASON: <one or two evidence-grounded sentences>"""


def retry_prompt(original_prompt, previous_output, reasons):
    return f"""{original_prompt}

Your previous output was not executable because: {', '.join(reasons)}.

Previous output:
{previous_output}

Audit again. Follow the selected strategy's exclusive error types and return
exactly the six requested fields using only visible numbered evidence."""
