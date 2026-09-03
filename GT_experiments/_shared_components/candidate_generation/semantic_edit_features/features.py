"""Gold-free lexical and semantic features for one counterfactual edit."""

from __future__ import annotations

import numpy as np

from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling
from game_theory_experiments_v8_4_candidate_ranker.features import (
    FEATURE_NAMES as LEXICAL_NAMES, candidate_features,
)

from .embeddings import claim_parts, normalise_text, text_key


SEMANTIC_NAMES = (
    "candidate_claim_cos", "candidate_reason_cos", "candidate_components_cos",
    "candidate_current_centroid_cos", "candidate_max_current_cos",
    "candidate_mean_current_cos", "candidate_max_other_cos",
    "candidate_mean_other_cos", "candidate_semantic_novelty",
    "claim_best_before", "claim_best_after", "claim_best_delta",
    "claim_centroid_before", "claim_centroid_after", "claim_centroid_delta",
    "component_min_before", "component_min_after", "component_min_delta",
    "component_mean_before", "component_mean_after", "component_mean_delta",
    "candidate_component_max", "candidate_component_min",
    "remove_unique_support", "add_uncovered_support",
)
FEATURE_NAMES = LEXICAL_NAMES + tuple(f"sem_{name}" for name in SEMANTIC_NAMES)


class SemanticCache:
    def __init__(self, values):
        self.values = values

    def vector(self, text):
        value = normalise_text(text)
        if not value:
            return None
        key = text_key(value)
        if key not in self.values:
            raise KeyError(f"Missing semantic embedding for text key {key[:12]}")
        vector = np.asarray(self.values[key], dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1e-12 else vector


def _cos(left, right):
    if left is None or right is None:
        return 0.0
    return float(np.clip(np.dot(left, right), -1.0, 1.0))


def _centroid(vectors):
    values = [value for value in vectors if value is not None]
    if not values:
        return None
    result = np.mean(values, axis=0)
    norm = np.linalg.norm(result)
    return result / norm if norm > 1e-12 else result


def _coverage(query_vectors, evidence_vectors):
    queries = [value for value in query_vectors if value is not None]
    evidence = [value for value in evidence_vectors if value is not None]
    if not queries or not evidence:
        return 0.0, 0.0
    best = [max(_cos(query, item) for item in evidence) for query in queries]
    return min(best), sum(best) / len(best)


def semantic_features(row, candidate_index, action, cache):
    sentences = dict(parse_numbered_ruling(row["numbered_ruling"]))
    p_indices = [
        index for index in row["proposer"].get("evidence", [])
        if index in sentences
    ]
    candidate = cache.vector(sentences.get(candidate_index, ""))
    current = [cache.vector(sentences[index]) for index in p_indices]
    other = [
        cache.vector(sentences[index]) for index in p_indices
        if index != candidate_index
    ]
    if action == "ADD":
        after = current + [candidate]
    elif action == "REMOVE":
        after = other
    else:
        raise KeyError(action)
    statement = cache.vector(row["statement"])
    reason = cache.vector(row["proposer"].get("reason", ""))
    components_text = row["proposer"].get("claim_components", "")
    components = cache.vector(components_text)
    component_vectors = [cache.vector(value) for value in claim_parts(row)]
    current_centroid, after_centroid = _centroid(current), _centroid(after)
    current_scores = [_cos(candidate, value) for value in current if value is not None]
    other_scores = [_cos(candidate, value) for value in other if value is not None]
    component_scores = [_cos(candidate, value) for value in component_vectors if value is not None]
    before_min, before_mean = _coverage(component_vectors, current)
    after_min, after_mean = _coverage(component_vectors, after)
    claim_before = max((_cos(statement, value) for value in current), default=0.0)
    claim_after = max((_cos(statement, value) for value in after), default=0.0)
    candidate_claim = _cos(candidate, statement)
    best_other_claim = max((_cos(statement, value) for value in other), default=0.0)
    return {
        "candidate_claim_cos": candidate_claim,
        "candidate_reason_cos": _cos(candidate, reason),
        "candidate_components_cos": _cos(candidate, components),
        "candidate_current_centroid_cos": _cos(candidate, current_centroid),
        "candidate_max_current_cos": max(current_scores, default=0.0),
        "candidate_mean_current_cos": sum(current_scores) / len(current_scores) if current_scores else 0.0,
        "candidate_max_other_cos": max(other_scores, default=0.0),
        "candidate_mean_other_cos": sum(other_scores) / len(other_scores) if other_scores else 0.0,
        "candidate_semantic_novelty": 1.0 - max(other_scores, default=0.0),
        "claim_best_before": claim_before,
        "claim_best_after": claim_after,
        "claim_best_delta": claim_after - claim_before,
        "claim_centroid_before": _cos(statement, current_centroid),
        "claim_centroid_after": _cos(statement, after_centroid),
        "claim_centroid_delta": _cos(statement, after_centroid) - _cos(statement, current_centroid),
        "component_min_before": before_min,
        "component_min_after": after_min,
        "component_min_delta": after_min - before_min,
        "component_mean_before": before_mean,
        "component_mean_after": after_mean,
        "component_mean_delta": after_mean - before_mean,
        "candidate_component_max": max(component_scores, default=0.0),
        "candidate_component_min": min(component_scores, default=0.0),
        "remove_unique_support": candidate_claim - best_other_claim if action == "REMOVE" else 0.0,
        "add_uncovered_support": max(0.0, candidate_claim - claim_before) if action == "ADD" else 0.0,
    }


def edit_features(row, candidate_index, action, cache):
    values = candidate_features(row, candidate_index)
    semantic = semantic_features(row, candidate_index, action, cache)
    values.update({f"sem_{key}": float(value) for key, value in semantic.items()})
    return values
