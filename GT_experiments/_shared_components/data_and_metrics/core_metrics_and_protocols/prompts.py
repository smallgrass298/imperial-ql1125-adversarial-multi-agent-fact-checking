"""Prompts used only by A3-GT-v2.

The Proposer and Judge remain the original A3 versions.  Only the Adversary
prompt changes, so the incentive intervention has one clear location.
"""

from multiagent.agents import SYSTEM_MSG


ADVERSARY_FORMAT = """Respond in EXACTLY this format:
VERDICT: <True|Half-True|False>
EVIDENCE_SENTENCES: [<3-6 most decisive evidence indices>]
EVIDENCE_ISSUE: <YES|NO>
TARGET_COMPONENT: <specific component only when your verdict differs; otherwise NONE>
REASON: <one or two sentences linking the decisive evidence to your verdict>"""


def adversary_prompt(statement, numbered_ruling, proposer_report):
    return (
        f"Claim: {statement}\n\n"
        f"Evidence sentences:\n{numbered_ruling}\n\n"
        f"Proposer report:\n{proposer_report}\n\n"
        "You are the ADVERSARY in an evidence-grounded audit. Your job is to "
        "verify the proposal, not to disagree automatically. Read the evidence "
        "and decide your own verdict. A well-supported confirmation and a real "
        "evidence-backed correction are equally successful. Changing a correct "
        "verdict without decisive counter-evidence is a serious error.\n\n"
        "First decide the verdict from the evidence. If it matches the "
        "Proposer, the system will record CONFIRM. If it differs, the system "
        "will record CHALLENGE, so identify the exact claim component that "
        "requires a different label. EVIDENCE_ISSUE is independent: use YES "
        "when the Proposer's cited evidence is weak, excessive, or mismatched "
        "even if the final verdict remains the same. Cite only the 3-6 most "
        "decisive sentences; do not copy the entire evidence list.\n\n"
        f"{ADVERSARY_FORMAT}"
    )
