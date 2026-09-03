"""Observable context and linear-Judge features.

No function in this module reads a gold label or gold evidence.
"""

from __future__ import annotations

import re


QUANTIFIERS = (
    "all", "every", "never", "only", "none", "always", "entire",
    "highest", "lowest", "first", "last", "more than", "less than",
)


def structural_tokens(statement, numbered_ruling):
    lowered = statement.lower()
    component_count = 1 + len(
        re.findall(r"\b(?:and|but|while|whereas|because|which)\b|[;]", lowered)
    )
    evidence_count = len(
        re.findall(r"(?m)^\s*\[\d+\]", numbered_ruling)
    )
    tokens = [
        f"STRUCT_COMPONENTS_{min(component_count, 6)}",
        f"STRUCT_EVIDENCE_{min(evidence_count // 5, 8)}",
    ]
    if any(term in lowered for term in QUANTIFIERS):
        tokens.append("STRUCT_QUANTIFIER")
    if re.search(r"\d", statement):
        tokens.append("STRUCT_NUMBER")
    if any(mark in statement for mark in ('"', "“", "”", "'")):
        tokens.append("STRUCT_QUOTATION")
    if re.search(r"\b(?:caused|led to|because|resulted|due to)\b", lowered):
        tokens.append("STRUCT_CAUSAL")
    if component_count >= 3:
        tokens.append("STRUCT_COMPOUND")
    if evidence_count >= 15:
        tokens.append("STRUCT_LONG_EVIDENCE")
    return tokens


def proposer_context(statement, numbered_ruling):
    tokens = " ".join(structural_tokens(statement, numbered_ruling))
    return (
        f"{tokens}\nCLAIM {statement}\nEVIDENCE_POOL {numbered_ruling}"
    )


def adversary_context(statement, numbered_ruling, proposer):
    tokens = structural_tokens(statement, numbered_ruling)
    tokens.extend(
        [
            f"P_LABEL_{proposer.get('label', -1)}",
            f"P_CITATIONS_{min(len(proposer.get('evidence', [])), 12)}",
        ]
    )
    if proposer.get("label") == 1:
        tokens.append("P_HALF_TRUE")
    return (
        f"{' '.join(tokens)}\nCLAIM {statement}\n"
        f"EVIDENCE_POOL {numbered_ruling}\n"
        f"PROPOSER_REASON {proposer.get('reason', '')}\n"
        f"PROPOSER_EVIDENCE {proposer.get('evidence', [])}"
    )


LINEAR_FEATURE_NAMES = (
    "grounding",
    "coverage",
    "label_reason",
    "citation_quality",
    "core_fact",
    "citation_validity",
    "evidence_focus",
    "efficiency",
)


def linear_report_features(role, judge_scores, token_budget=300.0):
    invalid_rate = float(
        role.get("invalid_citations", {}).get("rate", 0.0)
    )
    citations = len(role.get("evidence", []))
    if 3 <= citations <= 6:
        evidence_focus = 1.0
    elif citations == 0:
        evidence_focus = 0.0
    else:
        evidence_focus = max(0.0, 1.0 - abs(citations - 4.5) / 10.0)
    return {
        "grounding": float(judge_scores.get("grounding", 2.0)) / 4.0,
        "coverage": float(judge_scores.get("coverage", 2.0)) / 4.0,
        "label_reason": float(
            judge_scores.get("label_reason", 2.0)
        ) / 4.0,
        "citation_quality": float(
            judge_scores.get("citation_quality", 2.0)
        ) / 4.0,
        "core_fact": float(judge_scores.get("core_fact", 2.0)) / 4.0,
        "citation_validity": max(0.0, 1.0 - invalid_rate),
        "evidence_focus": evidence_focus,
        "efficiency": max(
            0.0,
            1.0 - float(role.get("generated_tokens", 0)) / token_budget,
        ),
    }
