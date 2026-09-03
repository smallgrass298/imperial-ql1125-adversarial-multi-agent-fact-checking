"""Stage-correct, gold-free features for P and A Routers."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np

from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling
from game_theory_experiments_v7.features import claim_features
from game_theory_experiments_v8_6_semantic_edits.embeddings import load_cache, text_key

from .config import PCA_DIMENSIONS
from .embeddings import claim_text, pool_text, p_report_text


PRE_LEXICAL_NAMES = (
    "claim_tokens", "pool_sentences", "claim_number_count",
    "claim_negation_count", "claim_boundary_count",
    "claim_conjunction_count", "claim_temporal_count",
    "claim_comparative_count", "claim_clause_count",
    "claim_entity_proxy_count", "pool_number_density",
    "pool_negation_density", "pool_claim_lexical_coverage",
    "top_relevance_gap",
)
PRE_SEMANTIC_NAMES = (
    tuple(f"semantic_claim_{index:02d}" for index in range(PCA_DIMENSIONS))
    + tuple(f"semantic_pool_{index:02d}" for index in range(PCA_DIMENSIONS))
    + ("semantic_claim_pool_cosine",)
)
P_FEATURE_NAMES = PRE_LEXICAL_NAMES + PRE_SEMANTIC_NAMES

P_ANTICIPATION_NAMES = (
    "anticipated_p_action_decompose", "anticipated_p_action_chain",
)
P_ANTICIPATION_FEATURE_NAMES = P_FEATURE_NAMES + P_ANTICIPATION_NAMES

P_REPORT_STRUCTURED_NAMES = (
    "p_action_decompose", "p_action_chain",
    "p_label_true", "p_label_half", "p_label_false", "p_label_invalid",
    "p_evidence_count", "p_evidence_pool_fraction", "p_citations_valid",
    "p_parsed_ok", "p_reason_tokens", "p_component_tokens",
    "p_reason_negation_count", "p_reason_boundary_count",
    "p_reason_number_count", "p_selected_evidence_claim_coverage",
)
P_REPORT_SEMANTIC_NAMES = (
    tuple(f"semantic_p_report_{index:02d}" for index in range(PCA_DIMENSIONS))
    + ("semantic_p_report_claim_cosine", "semantic_p_report_pool_cosine")
)
A_FEATURE_NAMES = P_FEATURE_NAMES + P_REPORT_STRUCTURED_NAMES + P_REPORT_SEMANTIC_NAMES

NEGATIONS = {"not", "no", "never", "neither", "without", "false", "incorrect"}
BOUNDARIES = {"all", "only", "always", "exactly", "entire", "first", "last", "every"}


class SemanticCache:
    def __init__(self, values):
        self.values = values

    @classmethod
    def load(cls, path):
        return cls(load_cache(path))

    def vector(self, text):
        key = text_key(text)
        if key not in self.values:
            raise KeyError(f"Missing semantic vector {key[:12]}")
        vector = np.asarray(self.values[key], dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1.0e-12 else vector


class TrainPCA:
    def __init__(self, dimensions=PCA_DIMENSIONS):
        self.dimensions = int(dimensions)

    def fit(self, vectors):
        matrix = np.asarray(vectors, dtype=np.float32)
        self.mean = matrix.mean(axis=0)
        centered = matrix - self.mean
        _, singular, right = np.linalg.svd(centered, full_matrices=False)
        dimensions = min(self.dimensions, right.shape[0])
        self.components = right[:dimensions].astype(np.float32)
        self.scales = (singular[:dimensions] / np.sqrt(max(1, len(matrix) - 1))).astype(np.float32)
        self.scales[self.scales < 1.0e-6] = 1.0
        return self

    def transform(self, vector):
        projected = self.components @ (np.asarray(vector, dtype=np.float32) - self.mean)
        values = projected / self.scales
        if len(values) < self.dimensions:
            values = np.pad(values, (0, self.dimensions - len(values)))
        return values.astype(np.float32)


def _unique_p_rows(train_rows):
    unique = {}
    for row in train_rows:
        unique[(int(row["index"]), row["p_action"])] = row
    return [unique[key] for key in sorted(unique)]


def fit_projectors(train_rows, cache, dimensions=PCA_DIMENSIONS):
    p_rows = _unique_p_rows(train_rows)
    claim_rows = {}
    for row in p_rows:
        claim_rows[int(row["index"])] = row
    representatives = [claim_rows[key] for key in sorted(claim_rows)]
    return {
        "claim": TrainPCA(dimensions).fit([cache.vector(claim_text(row)) for row in representatives]),
        "pool": TrainPCA(dimensions).fit([cache.vector(pool_text(row)) for row in representatives]),
        "p_report": TrainPCA(dimensions).fit([cache.vector(p_report_text(row)) for row in p_rows]),
    }


def save_projectors(path, projectors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(projectors, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_projectors(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def _cosine(left, right):
    return float(np.clip(np.dot(left, right), -1.0, 1.0))


def _tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def pre_features(row, cache, projectors):
    sentence_rows = parse_numbered_ruling(row["numbered_ruling"])
    view = {
        "indices": [index for index, _ in sentence_rows],
        "pool_size": len(sentence_rows), "mean_relevance": 0.0,
    }
    lexical = claim_features(row["statement"], row["numbered_ruling"], view)
    values = {name: float(lexical[name]) for name in PRE_LEXICAL_NAMES}
    claim_vector = cache.vector(claim_text(row))
    pool_vector = cache.vector(pool_text(row))
    for index, value in enumerate(projectors["claim"].transform(claim_vector)):
        values[f"semantic_claim_{index:02d}"] = float(value)
    for index, value in enumerate(projectors["pool"].transform(pool_vector)):
        values[f"semantic_pool_{index:02d}"] = float(value)
    values["semantic_claim_pool_cosine"] = _cosine(claim_vector, pool_vector)
    return values


def anticipation_features(row, cache, projectors):
    """Information available to P before any candidate P report exists."""
    values = pre_features(row, cache, projectors)
    values.update({
        "anticipated_p_action_decompose": float(row["p_action"] == "P-DECOMPOSE"),
        "anticipated_p_action_chain": float(row["p_action"] == "P-CHAIN"),
    })
    return values


def a_features(row, cache, projectors):
    values = pre_features(row, cache, projectors)
    report = row["proposer"]
    evidence = sorted(set(int(value) for value in report.get("evidence", [])))
    pool_rows = parse_numbered_ruling(row["numbered_ruling"])
    pool_map = dict(pool_rows)
    cited_text = " ".join(pool_map[index] for index in evidence if index in pool_map)
    claim_tokens = set(_tokens(row["statement"]))
    cited_tokens = set(_tokens(cited_text))
    reason_tokens = _tokens(report.get("reason", ""))
    component_tokens = _tokens(report.get("claim_components", ""))
    label = report.get("label")
    values.update({
        "p_action_decompose": float(row["p_action"] == "P-DECOMPOSE"),
        "p_action_chain": float(row["p_action"] == "P-CHAIN"),
        "p_label_true": float(label == 0),
        "p_label_half": float(label == 1),
        "p_label_false": float(label == 2),
        "p_label_invalid": float(label not in {0, 1, 2}),
        "p_evidence_count": min(1.0, len(evidence) / 8.0),
        "p_evidence_pool_fraction": len(evidence) / max(1, len(pool_rows)),
        "p_citations_valid": float(bool(report.get("citations_valid", True))),
        "p_parsed_ok": float(bool(report.get("parsed_ok", label in {0, 1, 2}))),
        "p_reason_tokens": min(1.0, len(reason_tokens) / 120.0),
        "p_component_tokens": min(1.0, len(component_tokens) / 80.0),
        "p_reason_negation_count": min(1.0, sum(token in NEGATIONS for token in reason_tokens) / 4.0),
        "p_reason_boundary_count": min(1.0, sum(token in BOUNDARIES for token in reason_tokens) / 4.0),
        "p_reason_number_count": min(1.0, sum(token.isdigit() for token in reason_tokens) / 4.0),
        "p_selected_evidence_claim_coverage": len(claim_tokens & cited_tokens) / max(1, len(claim_tokens)),
    })
    report_vector = cache.vector(p_report_text(row))
    claim_vector = cache.vector(claim_text(row))
    pool_vector = cache.vector(pool_text(row))
    for index, value in enumerate(projectors["p_report"].transform(report_vector)):
        values[f"semantic_p_report_{index:02d}"] = float(value)
    values["semantic_p_report_claim_cosine"] = _cosine(report_vector, claim_vector)
    values["semantic_p_report_pool_cosine"] = _cosine(report_vector, pool_vector)
    return values
