"""V5 prompts with distinct policies, a blind verdict, and pair assessment."""

from __future__ import annotations


P2_FORMAT = """Respond in EXACTLY this format:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<the smallest sufficient set of 1-6 evidence indices>]
REASON: <one or two evidence-grounded sentences>"""


PROPOSER_POLICY = {
    "PS-DIRECT": (
        "DIRECT CHECK. Use this method only as a direct one-fact check. "
        "Identify the single main factual proposition, locate sentences that "
        "directly support or contradict it, and do not create extra reasoning "
        "steps. Cite only 1-3 sentences needed to decide that main proposition."
    ),
    "PS-DECOMPOSE": (
        "COMPONENT CHECK. Identify every separately checkable factual component "
        "in the claim. Verify each component before combining the findings into "
        "one dataset label. A supported component must not hide an unsupported "
        "component. The final reason must state which component determines the "
        "verdict."
    ),
    "PS-BOUNDARY": (
        "LABEL-BOUNDARY CHECK. Explicitly inspect exact dates, numbers, names, "
        "quotations, comparisons, causal words, and scope words such as all, "
        "only, or never. Compare the strongest adjacent labels and choose True, "
        "Half-True, or False according to the full claim rather than tone."
    ),
    "PS-CHAIN": (
        "MULTI-HOP CHAIN CHECK. Identify the entities, events, dates, and "
        "relations that must be connected. Verify every required link and reject "
        "a shortcut that changes the entity, time, attribution, or causal "
        "relation. Cite the shortest complete chain, not disconnected facts."
    ),
}


ADVERSARY_POLICY = {
    "AS-BOUNDARY": (
        "SCOPE AND BOUNDARY AUDIT. Use the Proposer report directly. Split the "
        "claim into separately checkable components and check whether P omitted "
        "one. Inspect exact dates, numbers, names, comparisons, and scope words "
        "such as all, only, or never. Identify what controls the boundary between "
        "P's label and an adjacent label. Challenge only when the complete claim "
        "supports the alternative label better."
    ),
    "AS-FALSIFY": (
        "FALSIFICATION AUDIT. Use the Proposer report directly. Identify the "
        "claim component on which its verdict depends, then search for a decisive "
        "contradiction, exception, date/number mismatch, attribution error, or "
        "broken causal link. Do not challenge without a concrete failure."
    ),
    "AS-EVIDENCE": (
        "EVIDENCE AUDIT. Use the Proposer citations and reason directly. Check "
        "whether each citation exists and supports the stated reason, whether "
        "decisive evidence is missing, and whether a chain is complete. Repair "
        "citations without changing a correct label; challenge only if the "
        "grounding failure changes the supported label."
    ),
}


AUDIT_FORMAT = """Respond in EXACTLY this format:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<the smallest sufficient set of 1-6 evidence indices>]
DECISION: <CONFIRM|CHALLENGE>
PROPOSER_ERROR_FOUND: <YES|NO>
ERROR_TYPE: <NONE|LABEL_BOUNDARY|MISREAD_EVIDENCE|IGNORED_COMPONENT|UNSUPPORTED_REASONING|INVALID_CITATION>
CHECKED_COMPONENT: <specific component or NONE>
REASON: <one or two evidence-grounded sentences>"""


BLIND_JUDGE_FORMAT = """Respond in EXACTLY this format:
BLIND_VERDICT: <True|Half-True|False>
BLIND_EVIDENCE: [<the smallest sufficient set of 1-6 evidence indices>]
BLIND_REASON: <one or two evidence-grounded sentences>"""


PAIR_JUDGE_FORMAT = """Respond in EXACTLY this format using integer scores from 0 to 4:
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
B_GROUNDING: <0-4>
B_COVERAGE: <0-4>
B_LABEL_REASON: <0-4>
B_CITATION_QUALITY: <0-4>
B_CORE_FACT: <0-4>
PAIR_AWARE_VERDICT: <True|Half-True|False>
PAIR_AWARE_EVIDENCE: [<the smallest sufficient set of 1-6 evidence indices>]
PAIR_AWARE_REASON: <one or two evidence-grounded sentences>"""


def proposer_prompt(strategy, statement, numbered_ruling):
    return (
        f"Claim: {statement}\n\nEvidence sentences:\n{numbered_ruling}\n\n"
        f"Selected reasoning method: {strategy}\n{PROPOSER_POLICY[strategy]}\n\n"
        "The method changes the checking procedure, not the output schema.\n"
        f"{P2_FORMAT}"
    )


def adversary_prompt(strategy, statement, numbered_ruling, proposer_block):
    if strategy == "AS-INDEPENDENT":
        return (
            f"Claim: {statement}\n\nEvidence sentences:\n{numbered_ruling}\n\n"
            "INDEPENDENT RECHECK. The Proposer report is deliberately hidden. "
            "Derive a verdict from the claim and evidence without guessing what "
            "another agent said.\n\n"
            f"{P2_FORMAT}"
        )
    return (
        f"Claim: {statement}\n\nEvidence sentences:\n{numbered_ruling}\n\n"
        f"Proposer report:\n{proposer_block}\n\n"
        f"Selected audit method: {strategy}\n{ADVERSARY_POLICY[strategy]}\n\n"
        "CONFIRM requires the same verdict as P. CHALLENGE requires a different "
        "verdict, a concrete error type, a checked component, and evidence.\n\n"
        f"{AUDIT_FORMAT}"
    )


def blind_judge_prompt(statement, numbered_ruling):
    return (
        f"Claim: {statement}\n\nEvidence sentences:\n{numbered_ruling}\n\n"
        "Act as a blind evidence-based verifier. No Proposer or Adversary report "
        "is available. Decide the full claim from the evidence alone. Do not "
        "infer a gold annotation or use writing confidence.\n\n"
        f"{BLIND_JUDGE_FORMAT}"
    )


def pair_judge_prompt(
    statement, numbered_ruling, proposer_block, adversary_block, blind_block
):
    return (
        f"Claim: {statement}\n\nEvidence sentences:\n{numbered_ruling}\n\n"
        f"Proposer report:\n{proposer_block}\n\n"
        f"Adversary report:\n{adversary_block}\n\n"
        f"Previously sealed blind-verifier report:\n{blind_block}\n\n"
        "Score P, A, and B independently. GROUNDING asks whether cited evidence "
        "supports the report; COVERAGE asks whether verdict-critical components "
        "are checked; LABEL_REASON asks whether the verdict follows from the "
        "reason; CITATION_QUALITY asks whether citations are valid, relevant, "
        "and concise; CORE_FACT asks whether the central fact is correct. "
        "B is a sealed report created before P/A were shown. Also provide a "
        "pair-aware verdict after considering all reports. Do not use role names, "
        "confidence, or agreement as evidence.\n\n"
        f"{PAIR_JUDGE_FORMAT}"
    )
