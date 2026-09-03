"""Gold-free public prompts for the V13 bonded sequential PAJ game.

The strong Proposer prompt deliberately remains in :mod:`multiagent.agents`.
This module only defines the structured Adversary audit and the one anonymous
scoring Judge.  The Judge never receives the Proposer's bond.
"""

from __future__ import annotations

import hashlib
import re

from multiagent import common


VALID_BONDS = ("P-HIGH-BOND", "P-LOW-BOND")
BOND_LEAK_RE = re.compile(
    r"\b(?:P[-_ ]?(?:HIGH|LOW)[-_ ]?BOND|HIGH[-_ ]?BOND|LOW[-_ ]?BOND|"
    r"(?:P(?:roposer)?['’]s?|public|declared|this|the)\s+(?:commitment|bond)|"
    r"(?:my|our|the\s+player['’]s?|proposer['’]s?)\s+"
    r"(?:payoff|reward|incentive))\b",
    re.IGNORECASE,
)


def normalise_bond(bond: str) -> str:
    """Return one canonical public bond name or raise on a programming error."""

    value = str(bond).strip().upper().replace("_", "-")
    aliases = {
        "HIGH": "P-HIGH-BOND",
        "HIGH-BOND": "P-HIGH-BOND",
        "P-HIGH-BOND": "P-HIGH-BOND",
        "LOW": "P-LOW-BOND",
        "LOW-BOND": "P-LOW-BOND",
        "P-LOW-BOND": "P-LOW-BOND",
    }
    if value not in aliases:
        raise ValueError(f"unknown public bond: {bond!r}")
    return aliases[value]


def adversary_prompt(
    statement: str,
    evidence: str,
    proposer_block: str,
    bond: str,
) -> str:
    """Prompt A after it observes P's report and P's payoff commitment.

    ``bond`` is public game information, not evidence about the claim.  No gold
    label, gold evidence, or post-hoc task metric is accepted by this API.
    """

    canonical_bond = normalise_bond(bond)
    return f"""Claim: {statement}

Complete non-leaking numbered evidence pool:
{evidence}

Earlier Proposer report:
{proposer_block}

Public Proposer commitment: {canonical_bond}

You are the Adversary in a sequential audit. The commitment changes the
players' payoffs but is NOT evidence that the report is correct. Inspect the
claim, every material factual component, the cited sentences, and the unused
numbered evidence.

Your pre-declared private incentives are linear and outcome-based. A correct
ACCEPT earns +5 and accepting an incorrect P report earns -5. A challenge that
is actually adopted and improves the final task outcome earns +20 under
P-HIGH-BOND or +5 under P-LOW-BOND. A harmful adopted challenge earns -50, and
a baseless challenge that is correctly blocked earns -30. You never see the
answer key, so estimate these consequences only from the public evidence. The
Judge applies the same evidence rule under both commitments.

Choose ACCEPT when P's label and evidence set should be kept unchanged.
Choose CHALLENGE only when you can identify ONE exact atomic factual statement
in P's assessment or in the claim whose error changes the three-way label.
A challenge must propose a different label and cite decisive numbered evidence.
Do not challenge merely because your role is adversarial or because the bond is
high. Unsupported challenges are penalised.

The Judge must remain blind to the commitment. Do not mention a bond,
commitment, payoff, reward, or incentive in any returned field. Explain only
the claim and numbered evidence.

Return exactly these eight one-line fields, with no markdown or preface:
AUDIT_DECISION: <ACCEPT|CHALLENGE>
AUDITED_VERDICT: <True|Half-True|False>
TARGET_ATOMIC_FACT: <one exact factual statement, or NONE>
TARGET_IMPORTANCE: <CORE|SECONDARY|NONE>
ERROR_TYPE: <NONE|CONTRADICTION|ATTRIBUTION|DATE_QUANTITY|SCOPE|MISSING_SUPPORT|LABEL_BOUNDARY>
DECISIVE_EVIDENCE_SENTENCES: [<indices, or empty when ACCEPT>]
EVIDENCE_SENTENCES: [<complete minimal evidence set for AUDITED_VERDICT>]
REASON: <one or two evidence-grounded sentences>"""


def label_name(label: int) -> str:
    return common.TARGET_NAMES[label] if label in {0, 1, 2} else "Unparseable"


def candidate_block(report: dict) -> str:
    """Render either player through the same identity-free Judge interface."""

    indices = sorted({int(value) for value in report.get("evidence", [])})
    evidence = ", ".join(map(str, indices))
    reason = " ".join(str(report.get("reason", "")).split())
    return "\n".join(
        (
            f"VERDICT: {label_name(report.get('label', -1))}",
            f"EVIDENCE_SENTENCES: [{evidence}]",
            f"REASON: {reason}",
        )
    )


def candidate_order(claim_key: str) -> tuple[str, str]:
    """Map P/A to X/Y deterministically from a stable SHA-256 claim hash."""

    digest = hashlib.sha256(str(claim_key).encode("utf-8")).digest()
    return ("P", "A") if digest[0] % 2 == 0 else ("A", "P")


def judge_prompt(statement: str, evidence: str, x_block: str, y_block: str) -> str:
    """Create the single Judge prompt from already anonymised candidates."""

    return f"""Claim: {statement}

Complete non-leaking numbered evidence pool:
{evidence}

Anonymous Candidate X:
{x_block}

Anonymous Candidate Y:
{y_block}

Evaluate each candidate independently using only the claim and numbered
evidence. Candidate identity, strategy, confidence commitment, and every hidden
answer-key field are unavailable. Give a 0-to-5 score for each dimension:
D (direct label support): cited evidence directly justifies the label.
C (claim coverage): all material components of the claim are handled.
E (citation faithfulness): cited indices say what the report says they say.
K (core-fact correctness): the central fact and label boundary are correct.
H (unsupported-harm risk): unsupported assertions, misleading citations, or
invalid logic; 0 means no such harm and 5 means severe harm.

Do not choose a winner and do not create an independent third verdict. Return
exactly these two lines, with all five scores present and no other text:
X_SCORES: D=<0-5>, C=<0-5>, E=<0-5>, K=<0-5>, H=<0-5>
Y_SCORES: D=<0-5>, C=<0-5>, E=<0-5>, K=<0-5>, H=<0-5>"""


def build_anonymous_judge_prompt(
    statement: str,
    evidence: str,
    claim_key: str,
    proposer: dict,
    adversary: dict,
) -> tuple[str, str, str]:
    """Return ``(prompt, x_side, y_side)`` for the one anonymous Judge call."""

    if BOND_LEAK_RE.search(str(adversary.get("raw_output", adversary.get("reason", "")))):
        raise ValueError("A report would reveal P's hidden bond to Judge")
    x_side, y_side = candidate_order(claim_key)
    reports = {"P": proposer, "A": adversary}
    prompt = judge_prompt(
        statement,
        evidence,
        candidate_block(reports[x_side]),
        candidate_block(reports[y_side]),
    )
    return prompt, x_side, y_side


def adversary_retry_prompt(original: str, previous: str, reasons: list[str]) -> str:
    return f"""{original}

Your previous response was not executable because: {'; '.join(reasons)}.
Previous response:
{previous}

Return only the eight requested fields in their requested order. ACCEPT must
preserve P's label and evidence exactly. CHALLENGE must change the label and
provide one exact atomic target plus decisive visible evidence. Do not mention
the bond, commitment, payoff, reward, or incentive in any field."""
