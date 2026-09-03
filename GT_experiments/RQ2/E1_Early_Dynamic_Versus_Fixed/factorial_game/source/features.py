"""Observable text and structural features for V5 Routers and report scoring."""

from __future__ import annotations

import hashlib
import re

import numpy as np

from game_theory_experiments_v4.features import linear_report_features


QUANTIFIERS = (
    "all", "every", "never", "only", "none", "always", "entire",
)
COMPARISONS = (
    "more than", "less than", "higher", "lower", "highest", "lowest",
    "earlier", "later", "before", "after",
)
CAUSAL = ("caused", "led to", "because", "resulted", "due to")
NEGATIONS = ("not", "never", "no", "none", "without")


def _sentences(numbered_ruling):
    return [
        match.group(2).strip()
        for match in re.finditer(
            r"(?m)^\s*\[(\d+)\]\s*(.+)$", numbered_ruling
        )
    ]


def structural_feature_dict(statement, numbered_ruling, proposer=None):
    lowered = statement.lower()
    evidence_sentences = _sentences(numbered_ruling)
    words = re.findall(r"\b\w+\b", statement)
    entities = re.findall(r"\b[A-Z][A-Za-z.-]*(?:\s+[A-Z][A-Za-z.-]*)*\b", statement)
    dates = re.findall(r"\b(?:1[5-9]\d{2}|20\d{2}|21\d{2})\b", statement)
    numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", statement)
    connectors = re.findall(
        r"\b(?:and|but|while|whereas|because|which|who|that)\b|;",
        lowered,
    )
    claim_terms = set(re.findall(r"\b[a-z]{3,}\b", lowered))
    overlaps = []
    for sentence in evidence_sentences:
        terms = set(re.findall(r"\b[a-z]{3,}\b", sentence.lower()))
        union = claim_terms | terms
        overlaps.append(len(claim_terms & terms) / len(union) if union else 0.0)
    features = {
        "claim_words": float(len(words)),
        "claim_characters": float(len(statement)),
        "components": float(1 + len(connectors)),
        "entities": float(len(entities)),
        "dates": float(len(dates)),
        "numbers": float(len(numbers)),
        "evidence_sentences": float(len(evidence_sentences)),
        "quantifier": float(any(term in lowered for term in QUANTIFIERS)),
        "comparison": float(any(term in lowered for term in COMPARISONS)),
        "causal": float(any(term in lowered for term in CAUSAL)),
        "negation": float(any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in NEGATIONS)),
        "quotation": float(any(mark in statement for mark in ('"', "“", "”"))),
        "max_claim_evidence_overlap": float(max(overlaps, default=0.0)),
        "mean_claim_evidence_overlap": float(np.mean(overlaps) if overlaps else 0.0),
    }
    if proposer is not None:
        features.update(
            {
                "p_label_0": float(proposer.get("label") == 0),
                "p_label_1": float(proposer.get("label") == 1),
                "p_label_2": float(proposer.get("label") == 2),
                "p_citations": float(len(proposer.get("evidence", []))),
                "p_reason_words": float(
                    len(re.findall(r"\b\w+\b", proposer.get("reason", "")))
                ),
                "p_parsed": float(bool(proposer.get("parsed_ok", False))),
            }
        )
    return features


def proposer_context(statement, numbered_ruling):
    return f"CLAIM {statement}\nEVIDENCE_POOL {numbered_ruling}"


def adversary_context(statement, numbered_ruling, proposer):
    return (
        f"CLAIM {statement}\nEVIDENCE_POOL {numbered_ruling}\n"
        f"PROPOSER_LABEL {proposer.get('label', -1)}\n"
        f"PROPOSER_REASON {proposer.get('reason', '')}\n"
        f"PROPOSER_EVIDENCE {proposer.get('evidence', [])}"
    )


def context_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def report_features(role, scores):
    return linear_report_features(role, scores)


__all__ = [
    "adversary_context",
    "context_key",
    "proposer_context",
    "report_features",
    "structural_feature_dict",
]
