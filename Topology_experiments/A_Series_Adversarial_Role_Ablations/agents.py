"""
Agent role prompts for the multi-agent fact-checking experiments.
=================================================================

Design principles (see EXPERIMENT_PLAN.md for the full rationale):

  1. Every agent that produces an initial judgement uses the SAME P2 style
     (verdict first, then explanation) that is the strongest single-agent
     baseline (Macro F1 = 0.7897). We deliberately do NOT use the weaker
     free-form CoT (P3) style anywhere, to avoid embedding a known-inferior
     component in the system.

  2. Every agent that issues a verdict must also cite the evidence sentence
     indices it relied on, via an "EVIDENCE_SENTENCES: [i, j, ...]" line, so we
     can score evidence alignment (PolitiHop task definition).

  3. The system message and the label definitions are shared and constant, so
     agent TOPOLOGY is the only variable across configurations.
"""

# Shared system message.
#
# The system message matches the P2 baseline. The sentence-index note supports
# evidence citation without adding extra label-boundary instructions.
SYSTEM_MSG = (
    "You are an expert fact-checker. Your task is to verify political claims "
    "based on the provided evidence. Each evidence sentence is prefixed with "
    "its index in square brackets, e.g. [3]. You must classify each claim as "
    "exactly one of: True, Half-True, or False."
)

# Output-format block appended wherever an agent must emit a final decision.
_VERDICT_FORMAT = (
    "Respond in EXACTLY this format:\n"
    "VERDICT: <True|Half-True|False>\n"
    "EVIDENCE_SENTENCES: [<comma-separated indices of the evidence sentences "
    "you relied on, e.g. 3, 7, 12>]\n"
    "REASON: <one or two sentences>"
)


# --------------------------------------------------------------------------------------
# PROPOSER  (P2-style initial judgement) - used by every configuration
# --------------------------------------------------------------------------------------
def proposer_prompt(statement, numbered_ruling):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Give your verdict on the claim.\n{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# ADVERSARY  (challenges the proposer) - A2-2, A3
# --------------------------------------------------------------------------------------
def adversary_prompt(statement, numbered_ruling, proposer_block):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Another fact-checker gave this assessment:\n{proposer_block}\n\n"
        "You are the ADVERSARY. Your job is to check whether the assessment "
        "above is correct. Look for specific errors: an evidence sentence that "
        "was misread, a part of the claim that was ignored, or a wrong label "
        "boundary. Only disagree with the verdict if the evidence clearly "
        "supports a different label. If the assessment is well-supported by the "
        "evidence, say so and agree with the verdict.\n\n"
        f"Give YOUR verdict on the claim first, then a short reason.\n{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# Two specialised adversaries - A4 only
# --------------------------------------------------------------------------------------
def evidence_adversary_prompt(statement, numbered_ruling, proposer_block):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Another fact-checker gave this assessment:\n{proposer_block}\n\n"
        "You are the EVIDENCE ADVERSARY. Focus ONLY on evidence grounding: does "
        "each cited sentence actually say what the assessment claims it says? "
        "Are there evidence sentences that were overlooked or misquoted? Only "
        "disagree with the verdict if you find a concrete evidence error that "
        "would change the label. If the cited evidence genuinely supports the "
        "verdict, agree with it.\n\n"
        f"Give YOUR verdict based on the evidence first, then a short reason.\n{_VERDICT_FORMAT}"
    )


def logic_adversary_prompt(statement, numbered_ruling, proposer_block):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Another fact-checker gave this assessment:\n{proposer_block}\n\n"
        "You are the LOGIC ADVERSARY. Assume the cited evidence is real and "
        "focus ONLY on reasoning: is the inference from evidence to verdict "
        "logically sound? Only disagree if you find a clear reasoning flaw that "
        "would change the label (e.g. a genuinely mixed claim collapsed to a "
        "single label, or a clearly false claim softened to Half-True). If the "
        "reasoning is sound, agree with the verdict.\n\n"
        f"Give YOUR verdict based on the logic first, then a short reason.\n{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# REFINER  (Self-Refine style: same model revisits its own answer) - A2-3
# --------------------------------------------------------------------------------------
def refiner_prompt(statement, numbered_ruling, proposer_block):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Here is an initial assessment (produced by you):\n{proposer_block}\n\n"
        "Review your own assessment critically. Identify any mistakes: a "
        "misread evidence sentence, a wrong label boundary, an ignored part of "
        "the claim, or evidence you cited that does not actually support your "
        "verdict. Then produce a corrected FINAL assessment.\n"
        f"{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# SELF-RESOLVE  (Proposer resolves its own verdict vs the Adversary's) - A2-2
# --------------------------------------------------------------------------------------
def self_resolve_prompt(statement, numbered_ruling, proposer_block, adversary_block):
    """A2-2 final turn: the ORIGINAL Proposer defends/resolves its own verdict
    against the Adversary's challenge, WITHOUT an independent judge.

    Key design point (distinguishes A2-2 from A3-c): the resolver here IS the
    original author, so it holds its own position and only concedes when the
    adversary presents specific evidence that it cannot rebut. This models a
    two-agent system with no neutral arbiter -- the self-serving bias is the
    phenomenon under study. Contrast A3-c, where a neutral third party
    synthesises the two views with no prior stake."""
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"This was YOUR original assessment:\n{proposer_block}\n\n"
        f"An adversary challenged you:\n{adversary_block}\n\n"
        "You wrote the original assessment. Re-examine it honestly in light of "
        "the adversary's challenge. Where the adversary cites evidence that "
        "genuinely contradicts your verdict, update it; where your original "
        "reading is better supported by the evidence, keep it. Decide on the "
        "merits of the evidence, not on who argued harder, and issue your final "
        "verdict.\n"
        f"{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# REBUTTAL  (Proposer responds to Adversary's challenge) - A3R
# --------------------------------------------------------------------------------------
def rebuttal_prompt(statement, numbered_ruling, proposer_block, adversary_block):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Your original assessment:\n{proposer_block}\n\n"
        f"A challenger responded:\n{adversary_block}\n\n"
        "You are the original fact-checker. Consider the challenge above. If it "
        "raises a valid point backed by specific evidence, revise your verdict. "
        "If the challenge is weak or not supported by the evidence, defend your "
        "original verdict and explain why.\n\n"
        f"Give your FINAL verdict.\n{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# JUDGE  (neutral arbiter over the debate) - A2-1, A3, A4
# --------------------------------------------------------------------------------------
def judge_prompt(statement, numbered_ruling, debate_transcript):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"A panel of fact-checkers produced the following assessments:\n"
        f"{debate_transcript}\n\n"
        "You are the JUDGE. Read the evidence sentences yourself and form your "
        "own independent verdict. The fact-checkers above may disagree with each "
        "other; do NOT simply side with the challenger. A challenge is only valid "
        "if it points to specific evidence that contradicts the original "
        "assessment. If the original assessment is well-supported and the "
        "challenge does not cite stronger counter-evidence, you should uphold "
        "the original verdict. Cite the evidence indices that justify your "
        "decision.\n"
        f"{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# SYNTHESIS REFINER  (neutral synthesis of debate) - A3-c, A4-b
# --------------------------------------------------------------------------------------
def synthesis_refiner_prompt(statement, numbered_ruling, debate_transcript):
    """Synthesizes competing viewpoints into a final verdict. Unlike a Judge who
    arbitrates (upholding the original unless overturned), the Synthesizer is a
    NEUTRAL third party with no prior stake: it weighs both sides purely on
    evidence strength. This is the key contrast with A2-2's self_resolve, where
    the resolver is the original author defending its own verdict."""
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Two DIFFERENT fact-checkers debated this claim:\n{debate_transcript}\n\n"
        "You are a NEUTRAL third party with no prior position on this claim. You "
        "did not write either assessment. Weigh both views purely on the "
        "strength of the evidence they cite, giving neither any benefit of the "
        "doubt, and decide which label best fits the totality of the evidence.\n"
        f"{_VERDICT_FORMAT}"
    )


def format_block(tag, verdict_label, evidence_idxs, reason, target_names):
    """Render an agent's contribution for inclusion in a later prompt."""
    label = target_names[verdict_label] if verdict_label != -1 else "Unparseable"
    ev = ", ".join(str(i) for i in sorted(evidence_idxs)) if evidence_idxs else "none"
    return (f"[{tag}]\nVERDICT: {label}\nEVIDENCE_SENTENCES: [{ev}]\n"
            f"REASON: {reason}")
