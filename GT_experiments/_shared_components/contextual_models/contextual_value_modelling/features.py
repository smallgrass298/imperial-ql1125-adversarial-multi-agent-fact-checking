"""Small interpretable Router features; no text hashes or semantic embeddings."""

from __future__ import annotations

import re

from game_theory_experiments_v6_1.evidence_views import (
    lexical_coverage,
    parse_numbered_ruling,
    tokens,
)


NEGATIONS = {"not", "no", "never", "none", "without", "false", "neither"}
BOUNDARIES = {"all", "every", "only", "exactly", "before", "after", "more", "less", "most"}
CONJUNCTIONS = {"and", "or", "but", "while", "although", "both"}
TEMPORAL = {"before", "after", "during", "since", "until", "year", "month", "date"}
COMPARATIVES = {"more", "less", "higher", "lower", "largest", "smallest", "first", "last"}

CLAIM_FEATURE_NAMES = (
    "bias",
    "claim_tokens",
    "pool_sentences",
    "view_fraction",
    "view_relevance",
    "claim_number_count",
    "claim_negation_count",
    "claim_boundary_count",
    "claim_conjunction_count",
    "claim_temporal_count",
    "claim_comparative_count",
    "claim_clause_count",
    "claim_entity_proxy_count",
    "pool_number_density",
    "pool_negation_density",
    "pool_claim_lexical_coverage",
    "top_relevance_gap",
)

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
    "p_link_count",
    "p_selected_relevance",
    "a_view_overlap_with_p",
    "p_label_error_belief",
    "p_evidence_error_belief",
)

BELIEF_FEATURE_NAMES = tuple(
    name for name in POST_P_FEATURE_NAMES
    if name not in {"p_label_error_belief", "p_evidence_error_belief"}
)


def _bounded_count(words, vocabulary, denominator=3.0):
    return min(1.0, sum(word in vocabulary for word in words) / denominator)


def _sentence_relevance(statement, text):
    claim = {word for word in tokens(statement) if len(word) > 2}
    sentence = set(tokens(text))
    return len(claim & sentence) / max(1, len(claim))


def claim_features(statement, numbered_ruling, view):
    claim_words = tokens(statement)
    sentence_rows = parse_numbered_ruling(numbered_ruling)
    sentences = dict(sentence_rows)
    pool_words = [word for _, text in sentence_rows for word in tokens(text)]
    relevance = sorted(
        (_sentence_relevance(statement, text) for text in sentences.values()),
        reverse=True,
    )
    capitals = re.findall(r"(?<![.!?]\s)\b[A-Z][a-zA-Z'-]+", statement)
    return {
        "bias": 1.0,
        "claim_tokens": min(1.0, len(claim_words) / 80.0),
        "pool_sentences": min(1.0, len(sentence_rows) / 40.0),
        "view_fraction": len(view.get("indices", [])) / max(1, len(sentences)),
        "view_relevance": float(view.get("mean_relevance", 0.0)),
        "claim_number_count": min(1.0, len(re.findall(r"\b\d+(?:\.\d+)?\b", statement)) / 5.0),
        "claim_negation_count": _bounded_count(claim_words, NEGATIONS),
        "claim_boundary_count": _bounded_count(claim_words, BOUNDARIES),
        "claim_conjunction_count": _bounded_count(claim_words, CONJUNCTIONS, 4.0),
        "claim_temporal_count": _bounded_count(claim_words, TEMPORAL),
        "claim_comparative_count": _bounded_count(claim_words, COMPARATIVES),
        "claim_clause_count": min(1.0, (1 + len(re.findall(r"[,;:]", statement))) / 6.0),
        "claim_entity_proxy_count": min(1.0, len(set(capitals)) / 6.0),
        "pool_number_density": min(1.0, sum(bool(re.search(r"\d", text)) for text in sentences.values()) / max(1, len(sentences))),
        "pool_negation_density": min(1.0, sum(word in NEGATIONS for word in pool_words) / max(1, len(pool_words)) * 20.0),
        "pool_claim_lexical_coverage": lexical_coverage(statement, numbered_ruling, sentences.keys()),
        "top_relevance_gap": max(0.0, relevance[0] - relevance[1]) if len(relevance) > 1 else (relevance[0] if relevance else 0.0),
    }


def proposer_features(
    statement,
    numbered_ruling,
    p_view,
    a_view,
    proposer,
    label_error_belief=0.5,
    evidence_error_belief=0.5,
):
    values = claim_features(statement, numbered_ruling, p_view)
    label = proposer.get("label", -1)
    evidence = list(proposer.get("evidence", []))
    invalid = set(evidence) - set(p_view.get("indices", []))
    components = [part for part in str(proposer.get("claim_components", "")).split(";") if part.strip()]
    sentences = dict(parse_numbered_ruling(numbered_ruling))
    selected_relevance = [_sentence_relevance(statement, sentences[index]) for index in evidence if index in sentences]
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
        "p_link_count": min(1.0, len(re.findall(r"\d+", str(proposer.get("evidence_links", "")))) / 10.0),
        "p_selected_relevance": sum(selected_relevance) / len(selected_relevance) if selected_relevance else 0.0,
        "a_view_overlap_with_p": len(set(a_view.get("indices", [])) & set(evidence)) / max(1, len(evidence)),
        "p_label_error_belief": float(label_error_belief),
        "p_evidence_error_belief": float(evidence_error_belief),
    })
    return values
