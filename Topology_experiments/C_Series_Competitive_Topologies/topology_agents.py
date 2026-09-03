"""
Agent role prompts for the COMPETITIVE multi-agent comparison (multiagent2).
============================================================================

Unlike the role-ablation study in ../multiagent (where variants deliberately
remove a component from A3 to prove each role is necessary), the configurations
here are all FULLY-DESIGNED, competitive systems. At every agent count
(2 / 3 / 4) we build three DIFFERENT collaboration paradigms, each genuinely
trying to solve the task well -- none is intentionally crippled.

Goal: a fair "best-of-each-scale" comparison, so the effect of scale
(2 vs 3 vs 4 agents) is measured with each scale given its best shot, rather
than being dragged down by ablation variants.

Shared conventions (identical to ../multiagent, so results are comparable):
  - Base model: Llama-3.1-8B-Instruct, FP16, greedy (verdict-first P2 style).
  - Every deciding agent emits VERDICT + EVIDENCE_SENTENCES + REASON.
  - Numbered ruling so cited indices map onto annotated_evidence.
  - System message is the clean P2 one (no harmful label definitions).

Paradigms:
  2-agent:
    C2-1  Proposer + Judge            (independent arbitration)
    C2-2  Proposer + Verifier         (constructive evidence checking, self-decide)
    C2-3  Dual-Proposer consensus     (two independent experts reconcile)
  3-agent:
    C3-1  Proposer + Adversary + Judge   (adversarial debate -> arbiter)
    C3-2  Proposer + Verifier + Judge    (constructive check -> arbiter)
    C3-3  Proposer + Critic + Reviser    (iterative constructive improvement)
  4-agent:
    C4-1  Proposer + EvidenceAdv + LogicAdv + Judge   (multi-dimensional challenge)
    C4-2  Proposer + Adversary + Verifier + Judge     (challenge + check -> arbiter)
    C4-3  Dual-Proposer + Adversary + Judge           (panel + challenge -> arbiter)
"""

# Clean P2 system message (identical to ../multiagent after the label-definition fix).
SYSTEM_MSG = (
    "You are an expert fact-checker. Your task is to verify political claims "
    "based on the provided evidence. Each evidence sentence is prefixed with "
    "its index in square brackets, e.g. [3]. You must classify each claim as "
    "exactly one of: True, Half-True, or False."
)

_VERDICT_FORMAT = (
    "Respond in EXACTLY this format:\n"
    "VERDICT: <True|Half-True|False>\n"
    "EVIDENCE_SENTENCES: [<comma-separated indices of the evidence sentences "
    "you relied on, e.g. 3, 7, 12>]\n"
    "REASON: <one or two sentences>"
)


# --------------------------------------------------------------------------------------
# PROPOSER  (shared initial judgement, P2 style)
# --------------------------------------------------------------------------------------
def proposer_prompt(statement, numbered_ruling):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Give your verdict on the claim.\n{_VERDICT_FORMAT}"
    )


def proposer_prompt_v2(statement, numbered_ruling):
    """A second, independently-framed proposer for dual-proposer panels (C2-3,
    C4-3). Different wording ensures the two experts do not produce byte-identical
    greedy outputs, so their consensus/disagreement is meaningful."""
    return (
        f"Statement to verify: {statement}\n\n"
        f"Available evidence:\n{numbered_ruling}\n\n"
        "As an independent fact-checker, examine the evidence and decide whether "
        f"the statement is True, Half-True, or False.\n{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# ADVERSARY  (challenges; used where a debate role is wanted)
# --------------------------------------------------------------------------------------
def adversary_prompt(statement, numbered_ruling, proposer_block):
    # NOTE: kept BYTE-IDENTICAL to ../multiagent/agents.py adversary_prompt so
    # that C3-1 here == A3 there (fair cross-folder comparison).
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
# Two specialised adversaries - C4-1 (kept BYTE-IDENTICAL to ../multiagent A4)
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
# VERIFIER  (CONSTRUCTIVE evidence checking -- NOT an adversary)
# --------------------------------------------------------------------------------------
def verifier_prompt(statement, numbered_ruling, proposer_block):
    """A constructive checker: it does not try to overturn the verdict, it
    checks that every cited evidence index genuinely supports the claim as
    stated, flags unsupported citations, and adds any relevant evidence the
    proposer missed. Then it gives its own best-supported verdict."""
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"A fact-checker gave this assessment:\n{proposer_block}\n\n"
        "You are the VERIFIER. Your goal is to make the assessment as accurate "
        "as possible (not to argue against it). Check that each cited evidence "
        "sentence actually supports what it is used for, drop citations that do "
        "not, and add any relevant evidence sentence that was missed. Based on "
        "this corrected evidence set, give the best-supported verdict.\n\n"
        f"Give your verdict, then a short reason.\n{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# CRITIC  (points out concrete problems, constructively) - C3-3
# --------------------------------------------------------------------------------------
def critic_prompt(statement, numbered_ruling, proposer_block):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"A fact-checker gave this assessment:\n{proposer_block}\n\n"
        "You are the CRITIC. Constructively list the concrete issues with the "
        "assessment: any evidence misread, any part of the claim not addressed, "
        "any weak reasoning step. Be specific and cite evidence indices. Your "
        "aim is to help produce a correct final verdict, so also note what the "
        "assessment got right.\n\n"
        f"Give your own tentative verdict, then the issues.\n{_VERDICT_FORMAT}"
    )


def reviser_prompt(statement, numbered_ruling, proposer_block, critic_block):
    """Final step of C3-3: integrates the critic's concrete points into a
    corrected final verdict. Constructive, not adversarial arbitration."""
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Initial assessment:\n{proposer_block}\n\n"
        f"Critic's review:\n{critic_block}\n\n"
        "You are the REVISER. Produce the best final assessment by fixing the "
        "concrete issues the critic raised while keeping what was correct. "
        "Decide on the evidence, and give the final verdict.\n"
        f"{_VERDICT_FORMAT}"
    )


# --------------------------------------------------------------------------------------
# JUDGE  (neutral arbiter, sees the full transcript)
# --------------------------------------------------------------------------------------
def judge_prompt(statement, numbered_ruling, debate_transcript):
    # NOTE: kept BYTE-IDENTICAL to ../multiagent/agents.py judge_prompt. The
    # earlier shortened version dropped the "do NOT simply side with the
    # challenger / uphold the original unless overturned" guard, which is what
    # made A3 robust; without it the judge drifts toward the adversary. Restored.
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
# CONSENSUS  (reconcile two independent expert verdicts) - C2-3
# --------------------------------------------------------------------------------------
def consensus_prompt(statement, numbered_ruling, expert1_block, expert2_block):
    """Two independent experts assessed the claim; reconcile them into one
    verdict on the evidence. Used as the deciding step of the dual-proposer
    panel (still 2 distinct agents: the reconciler reuses expert-1's role)."""
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Two independent experts assessed this claim.\n"
        f"Expert 1:\n{expert1_block}\n\n"
        f"Expert 2:\n{expert2_block}\n\n"
        "Reconcile the two assessments. Where they agree, confirm on the "
        "evidence; where they differ, decide which verdict the evidence better "
        "supports. Give the final verdict.\n"
        f"{_VERDICT_FORMAT}"
    )


def format_block(tag, verdict_label, evidence_idxs, reason, target_names):
    label = target_names[verdict_label] if verdict_label != -1 else "Unparseable"
    ev = ", ".join(str(i) for i in sorted(evidence_idxs)) if evidence_idxs else "none"
    return (f"[{tag}]\nVERDICT: {label}\nEVIDENCE_SENTENCES: [{ev}]\n"
            f"REASON: {reason}")
