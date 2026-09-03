"""Observable features for ranking one ADD or REMOVE evidence candidate."""

from __future__ import annotations

import re

from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling, tokens


NEGATIONS = {"not", "no", "never", "none", "without", "false", "denied"}
BOUNDARIES = {"all", "every", "only", "exactly", "before", "after", "more", "less", "first", "last"}

FEATURE_NAMES = (
    "bias", "candidate_claim_overlap", "candidate_reason_overlap",
    "candidate_component_overlap", "candidate_uncovered_claim_overlap",
    "candidate_mean_p_overlap", "candidate_max_p_overlap",
    "candidate_unique_vs_p", "candidate_pool_centrality",
    "candidate_length", "candidate_position", "candidate_number_overlap",
    "candidate_negation", "candidate_boundary", "p_evidence_count",
    "p_claim_coverage", "remove_unique_claim_fraction", "remove_redundancy",
)


def _set(text):
    return {word for word in tokens(text) if len(word) > 2}


def _jaccard(left, right):
    left, right = set(left), set(right)
    return len(left & right) / len(left | right) if left | right else 0.0


def candidate_features(row, candidate_index):
    sentences = dict(parse_numbered_ruling(row["numbered_ruling"]))
    p = row["proposer"]
    p_indices = [index for index in p.get("evidence", []) if index in sentences]
    candidate = _set(sentences.get(candidate_index, ""))
    claim = _set(row["statement"])
    reason = _set(p.get("reason", ""))
    components = _set(p.get("claim_components", ""))
    p_sets = [_set(sentences[index]) for index in p_indices]
    p_union = set().union(*p_sets) if p_sets else set()
    other_sets = [words for index, words in zip(p_indices, p_sets) if index != candidate_index]
    other_union = set().union(*other_sets) if other_sets else set()
    pool_sets = [_set(text) for text in sentences.values()]
    overlaps = [
        _jaccard(candidate, words)
        for index, words in zip(p_indices, p_sets)
        if index != candidate_index
    ]
    pool_overlaps = [_jaccard(candidate, words) for words in pool_sets if words != candidate]
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", row["statement"]))
    candidate_text = sentences.get(candidate_index, "")
    candidate_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", candidate_text))
    ordered = sorted(sentences)
    position = ordered.index(candidate_index) / max(1, len(ordered) - 1) if candidate_index in sentences else 0.0
    return {
        "bias": 1.0,
        "candidate_claim_overlap": len(candidate & claim) / max(1, len(claim)),
        "candidate_reason_overlap": len(candidate & reason) / max(1, len(reason)),
        "candidate_component_overlap": len(candidate & components) / max(1, len(components)),
        "candidate_uncovered_claim_overlap": len(candidate & (claim - p_union)) / max(1, len(claim)),
        "candidate_mean_p_overlap": sum(overlaps) / len(overlaps) if overlaps else 0.0,
        "candidate_max_p_overlap": max(overlaps, default=0.0),
        "candidate_unique_vs_p": len(candidate - p_union) / max(1, len(candidate)),
        "candidate_pool_centrality": sum(pool_overlaps) / len(pool_overlaps) if pool_overlaps else 0.0,
        "candidate_length": min(1.0, len(candidate) / 50.0),
        "candidate_position": position,
        "candidate_number_overlap": float(bool(claim_numbers & candidate_numbers)),
        "candidate_negation": float(bool(candidate & NEGATIONS)),
        "candidate_boundary": float(bool(candidate & BOUNDARIES)),
        "p_evidence_count": min(1.0, len(p_indices) / 10.0),
        "p_claim_coverage": len(claim & p_union) / max(1, len(claim)),
        "remove_unique_claim_fraction": len((candidate & claim) - other_union) / max(1, len(claim)),
        "remove_redundancy": len(candidate & other_union) / max(1, len(candidate)),
    }
