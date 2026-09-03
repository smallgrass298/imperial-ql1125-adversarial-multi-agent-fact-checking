"""P2-compatible generation prompts for contextual P/A strategies."""

from __future__ import annotations

from multiagent.agents import SYSTEM_MSG


P2_FORMAT = """Respond in EXACTLY this P2 format:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<3-6 decisive evidence indices>]
REASON: <one or two sentences that directly justify the verdict>"""


PROPOSER_POLICY = {
    "PS-DIRECT": (
        "Use direct evidence synthesis. This policy is for claims with one "
        "main factual proposition. Identify the smallest decisive evidence "
        "set, decide whether it supports or contradicts the claim, and avoid "
        "unnecessary decomposition or speculation."
    ),
    "PS-DECOMPOSE": (
        "Use component-wise claim decomposition. Split the claim internally "
        "into its distinct factual components, check every component against "
        "the evidence, then combine the component findings into one dataset "
        "label. Do not ignore a component merely because another component is "
        "well supported."
    ),
    "PS-BOUNDARY": (
        "Use label-boundary calibration. Identify verdict-critical words such "
        "as all, every, never, only, exact numbers, dates, quotations, causal "
        "claims, and comparisons. Test the strongest plausible case for each "
        "adjacent label. Ensure that the final label follows the full claim "
        "rather than automatically using Half-True whenever any peripheral "
        "detail is correct."
    ),
    "PS-CHAIN": (
        "Use multi-hop evidence-chain reasoning. Build the shortest complete "
        "chain that connects the relevant entities, events, dates, and causal "
        "or relational steps. Check every link for entity and time consistency "
        "and cite only the sentences needed for the complete chain."
    ),
}


ADVERSARY_POLICY = {
    "AS-BOUNDARY": (
        "Audit the Proposer's label boundary. Check whether its own reason "
        "actually supports its chosen label, especially around True versus "
        "Half-True and Half-True versus False. Construct the strongest adjacent "
        "alternative label and challenge only when it is better supported."
    ),
    "AS-FALSIFY": (
        "Audit by verdict-critical component falsification. Identify the exact "
        "claim component on which the Proposer's verdict depends and search for "
        "a decisive contradiction, exception, numerical mismatch, attribution "
        "error, or broken causal link. Distinguish evidence against the original "
        "claim from evidence that proves the Proposer's verdict is wrong."
    ),
    "AS-EVIDENCE": (
        "Audit evidence grounding. Verify that the Proposer's cited indices "
        "support its reason, that decisive evidence was not omitted, and that "
        "the evidence chain is sufficient and concise. A citation problem may "
        "be repaired without changing a correct verdict; challenge the verdict "
        "only when the grounding problem changes the supported label."
    ),
}


AUDIT_FORMAT = """Respond in EXACTLY this format:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<3-6 decisive evidence indices>]
DECISION: <CONFIRM|CHALLENGE>
PROPOSER_ERROR_FOUND: <YES|NO>
ERROR_TYPE: <NONE|LABEL_BOUNDARY|MISREAD_EVIDENCE|IGNORED_COMPONENT|UNSUPPORTED_REASONING|INVALID_CITATION>
CHECKED_COMPONENT: <specific component or NONE>
REASON: <one or two evidence-grounded sentences>"""


INDEPENDENT_FORMAT = """Respond in EXACTLY this P2 format:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<3-6 decisive evidence indices>]
REASON: <one or two sentences based only on your independent reading>"""


JUDGE_FORMAT = """Respond in EXACTLY this format using integer scores from 0 to 4:
P_GROUNDING: <0-4>
P_COVERAGE: <0-4>
P_LABEL_REASON: <0-4>
P_CITATION_QUALITY: <0-4>
P_CORE_FACT: <0-4>
A_GROUNDING: <0-4>
A_COVERAGE: <0-4>
A_LABEL_REASON: <0-4>
A_CITATION_QUALITY: <0-4>
A_CORE_FACT: <0-4>
INDEPENDENT_VERDICT: <True|Half-True|False>
INDEPENDENT_EVIDENCE: [<3-6 decisive evidence indices>]
REASON: <one short sentence explaining the independent verdict>"""


def proposer_prompt(strategy, statement, numbered_ruling):
    if strategy not in PROPOSER_POLICY:
        raise KeyError(strategy)
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Reasoning policy selected by the payoff router: {strategy}\n"
        f"{PROPOSER_POLICY[strategy]}\n\n"
        "Give the final fact-checking report. The policy changes the reasoning "
        "procedure, not the shared P2 output format.\n"
        f"{P2_FORMAT}"
    )


def independent_adversary_prompt(statement, numbered_ruling):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        "Use blind independent rechecking. The other fact-checker's report is "
        "intentionally hidden to prevent anchoring. Derive your own verdict and "
        "minimal evidence set before any comparison is made by the mechanism.\n\n"
        f"{INDEPENDENT_FORMAT}"
    )


def adversary_prompt(strategy, statement, numbered_ruling, proposer_block):
    if strategy == "AS-INDEPENDENT":
        return independent_adversary_prompt(statement, numbered_ruling)
    if strategy not in ADVERSARY_POLICY:
        raise KeyError(strategy)
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Proposer report:\n{proposer_block}\n\n"
        f"Audit policy selected by the payoff router: {strategy}\n"
        f"{ADVERSARY_POLICY[strategy]}\n\n"
        "DECISION and VERDICT must agree: CONFIRM requires the same verdict as "
        "the Proposer; CHALLENGE requires a different verdict, a concrete error "
        "type, and evidence. PROPOSER_ERROR_FOUND means an error in the "
        "Proposer report, not evidence that merely contradicts the original "
        "claim.\n\n"
        f"{AUDIT_FORMAT}"
    )


def judge_prompt(statement, numbered_ruling, proposer_block, adversary_block):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Proposer report:\n{proposer_block}\n\n"
        f"Adversary report:\n{adversary_block}\n\n"
        "You are a fixed quality assessor, not a strategic player. Score each "
        "report independently. GROUNDING measures whether cited evidence "
        "supports the report; COVERAGE measures coverage of verdict-critical "
        "claim components; LABEL_REASON measures consistency between the label "
        "and reason; CITATION_QUALITY measures validity, relevance, and "
        "conciseness of citations; CORE_FACT measures whether the report gets "
        "the central fact rather than a peripheral detail right. Do not use "
        "writing confidence, role identity, or mere disagreement as quality. "
        "Also provide your own evidence-based fallback verdict. A separately "
        "trained linear function will combine your dimension scores; do not "
        "declare a winner.\n\n"
        f"{JUDGE_FORMAT}"
    )
