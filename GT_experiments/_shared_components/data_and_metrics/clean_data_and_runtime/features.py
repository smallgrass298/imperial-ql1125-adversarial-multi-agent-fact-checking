"""Observable state features for V6.1 belief and action-value policies."""

from __future__ import annotations

import re
import hashlib
import math

from .config import HASHED_TEXT_DIM
from .evidence_views import lexical_coverage, parse_numbered_ruling, tokens


BASE_CLAIM_FEATURE_NAMES = (
    "bias",
    "claim_tokens",
    "pool_sentences",
    "view_fraction",
    "view_relevance",
    "claim_number_count",
    "claim_negation_count",
    "claim_boundary_count",
)

HASHED_TEXT_FEATURE_NAMES = tuple(
    f"claim_hash_{index:02d}" for index in range(HASHED_TEXT_DIM)
)

CLAIM_FEATURE_NAMES = BASE_CLAIM_FEATURE_NAMES + HASHED_TEXT_FEATURE_NAMES

POST_P_FEATURE_NAMES = CLAIM_FEATURE_NAMES + (
    "p_label_true",
    "p_label_half",
    "p_label_false",
    "p_parsed",
    "p_evidence_count",
    "p_invalid_view_citation_rate",
    "p_lexical_coverage",
    "p_reason_tokens",
    "p_component_count",
    "a_view_overlap_with_p",
    "p_error_belief",
)

BELIEF_FEATURE_NAMES = tuple(
    name for name in POST_P_FEATURE_NAMES if name != "p_error_belief"
)

NEGATIONS = {"not", "no", "never", "none", "without", "false"}
BOUNDARIES = {"all", "every", "only", "exactly", "before", "after", "more", "less"}


def _hashed_text_features(statement):
    """Deterministic signed word/bigram hashing with no fitted vocabulary."""
    words = [word for word in tokens(statement) if len(word) > 1]
    units = words + [f"{left}::{right}" for left, right in zip(words, words[1:])]
    values = [0.0] * HASHED_TEXT_DIM
    for unit in units:
        digest = hashlib.sha256(unit.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % HASHED_TEXT_DIM
        sign = 1.0 if digest[4] & 1 else -1.0
        values[bucket] += sign
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return {
        name: values[index] / norm
        for index, name in enumerate(HASHED_TEXT_FEATURE_NAMES)
    }


def claim_features(statement, numbered_ruling, view):
    claim_tokens = tokens(statement)
    pool_size = len(parse_numbered_ruling(numbered_ruling))
    values = {
        "bias": 1.0,
        "claim_tokens": min(1.0, len(claim_tokens) / 80.0),
        "pool_sentences": min(1.0, pool_size / 40.0),
        "view_fraction": len(view.get("indices", [])) / max(1, pool_size),
        "view_relevance": float(view.get("mean_relevance", 0.0)),
        "claim_number_count": min(1.0, len(re.findall(r"\b\d+(?:\.\d+)?\b", statement)) / 5.0),
        "claim_negation_count": min(1.0, sum(token in NEGATIONS for token in claim_tokens) / 3.0),
        "claim_boundary_count": min(1.0, sum(token in BOUNDARIES for token in claim_tokens) / 3.0),
    }
    values.update(_hashed_text_features(statement))
    return values


def proposer_features(statement, numbered_ruling, p_view, a_view, proposer, error_belief=0.5):
    values = claim_features(statement, numbered_ruling, p_view)
    label = proposer.get("label", -1)
    evidence = list(proposer.get("evidence", []))
    invalid = set(evidence) - set(p_view.get("indices", []))
    components = [part for part in str(proposer.get("claim_components", "")).split(";") if part.strip()]
    values.update({
        "p_label_true": float(label == 0),
        "p_label_half": float(label == 1),
        "p_label_false": float(label == 2),
        "p_parsed": float(bool(proposer.get("parsed_ok"))),
        "p_evidence_count": min(1.0, len(evidence) / 8.0),
        "p_invalid_view_citation_rate": len(invalid) / len(evidence) if evidence else 0.0,
        "p_lexical_coverage": lexical_coverage(statement, numbered_ruling, evidence),
        "p_reason_tokens": min(1.0, len(tokens(proposer.get("reason", ""))) / 100.0),
        "p_component_count": min(1.0, len(components) / 6.0),
        "a_view_overlap_with_p": len(set(a_view.get("indices", [])) & set(evidence)) / max(1, len(evidence)),
        "p_error_belief": float(error_belief),
    })
    return values


def vector(values, names):
    return [float(values.get(name, 0.0)) for name in names]
