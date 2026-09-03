"""Train-only linear report scorer and alternative final-decision rules."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression

from game_theory_experiments_v2.metrics import fever_correct
from game_theory_experiments_v4.features import LINEAR_FEATURE_NAMES

from .config import VALID_LABELS
from .features import report_features


def _clean(value):
    return 0.0 if np.isnan(float(value)) else float(value)


def report_target(role, true_label, gold_sets, weights):
    correct = float(role["label"] == true_label)
    precision = _clean(role.get("evidence_precision", 0.0))
    recall = _clean(role.get("evidence_recall", 0.0))
    joint = float(
        fever_correct(role["label"], true_label, role["evidence"], gold_sets)
    )
    invalid = float(role["invalid_citations"]["rate"])
    return float(
        np.clip(
            weights["correct"] * correct
            + weights["precision"] * precision
            + weights["recall"] * recall
            + weights["fever"] * joint
            - weights["invalid"] * invalid,
            0.0,
            1.0,
        )
    )


class LinearReportScorer:
    def __init__(self):
        self.weights = {
            name: 1.0 / len(LINEAR_FEATURE_NAMES)
            for name in LINEAR_FEATURE_NAMES
        }
        self.fit_summary = {}

    def fit(self, feature_rows, targets):
        matrix = np.asarray(
            [
                [float(row[name]) for name in LINEAR_FEATURE_NAMES]
                for row in feature_rows
            ]
        )
        targets = np.asarray(targets, dtype=float)
        raw, residual = nnls(matrix, targets)
        if raw.sum() <= 0:
            raw = np.ones(len(LINEAR_FEATURE_NAMES))
        raw /= raw.sum()
        self.weights = dict(zip(LINEAR_FEATURE_NAMES, map(float, raw)))
        prediction = matrix @ raw
        self.fit_summary = {
            "n_reports": len(targets),
            "rmse": float(np.sqrt(np.mean((prediction - targets) ** 2))),
            "nnls_residual": float(residual),
        }
        return self

    def score(self, features):
        return float(
            sum(self.weights[name] * float(features[name]) for name in self.weights)
        )


class PairwiseReportSelector:
    """Learn whether P or A is better from the difference of observable features."""

    def __init__(self, c=1.0):
        self.c = float(c)
        self.model = LogisticRegression(
            C=self.c,
            solver="liblinear",
            fit_intercept=True,
            max_iter=2000,
        )
        self.fit_summary = {}

    @staticmethod
    def _vector(p_features, a_features):
        return np.asarray(
            [
                float(p_features[name]) - float(a_features[name])
                for name in LINEAR_FEATURE_NAMES
            ],
            dtype=float,
        )

    def fit(self, rows):
        matrix = []
        labels = []
        weights = []
        for row in rows:
            delta = float(row["p_target"]) - float(row["a_target"])
            if abs(delta) <= 1e-12:
                continue
            vector = self._vector(row["p_features"], row["a_features"])
            p_better = int(delta > 0)
            matrix.extend((vector, -vector))
            labels.extend((p_better, 1 - p_better))
            magnitude = max(0.05, min(1.0, abs(delta)))
            weights.extend((magnitude, magnitude))
        matrix = np.asarray(matrix)
        labels = np.asarray(labels)
        self.model.fit(matrix, labels, sample_weight=np.asarray(weights))
        self.fit_summary = {
            "preference_pairs": len(labels) // 2,
            "training_accuracy": float(
                np.mean(self.model.predict(matrix) == labels)
            ),
        }
        return self

    def p_probability(self, p_features, a_features):
        vector = self._vector(p_features, a_features).reshape(1, -1)
        return float(self.model.predict_proba(vector)[0, 1])


def pair_aware_role(record):
    pair = record["pair_judge"]
    return {
        "role": "PairAwareJudge",
        "label": pair["pair_aware_label"],
        "evidence": list(pair["pair_aware_evidence"]),
        "reason": pair["pair_aware_reason"],
        "parsed_ok": pair["pair_aware_label"] in VALID_LABELS,
        "prompt_tokens": pair["prompt_tokens"],
        "generated_tokens": pair["generated_tokens"],
        "latency_s": pair["latency_s"],
    }


def scored_candidates(record, scorer):
    scores = record["pair_judge"]["scores"]
    return {
        "P": (
            record["proposer"],
            scorer.score(report_features(record["proposer"], scores["P"])),
        ),
        "A": (
            record["adversary"],
            scorer.score(report_features(record["adversary"], scores["A"])),
        ),
        "B": (
            record["blind_judge"],
            scorer.score(report_features(record["blind_judge"], scores["B"])),
        ),
    }


def decide(
    record,
    scorer,
    rule="blind_close",
    threshold=0.05,
    pairwise_selector=None,
):
    candidates = scored_candidates(record, scorer)
    proposer, p_score = candidates["P"]
    adversary, a_score = candidates["A"]
    blind, b_score = candidates["B"]
    pair = pair_aware_role(record)
    p_label = proposer["label"]
    a_label = adversary["label"]
    p_probability = None
    selector_confidence = None

    if rule.startswith("selector_"):
        if pairwise_selector is None:
            raise ValueError(f"{rule} requires a pairwise selector")
        score_rows = record["pair_judge"]["scores"]
        p_features = report_features(proposer, score_rows["P"])
        a_features = report_features(adversary, score_rows["A"])
        p_probability = pairwise_selector.p_probability(
            p_features, a_features
        )
        selector_confidence = abs(p_probability - 0.5) * 2.0

    if rule == "three_way":
        source = max(("P", "A", "B"), key=lambda key: candidates[key][1])
        role = candidates[source][0]
    elif p_label == a_label and p_label in VALID_LABELS:
        source = "P" if p_score >= a_score else "A"
        role = proposer if source == "P" else adversary
    elif rule.startswith("selector_"):
        if selector_confidence >= threshold or rule == "selector_pa":
            source = "P" if p_probability >= 0.5 else "A"
            role = proposer if source == "P" else adversary
        elif rule == "selector_blind":
            source, role = "B", blind
        elif rule == "selector_pair":
            source, role = "J", pair
        else:
            raise ValueError(rule)
    elif rule == "pa_only" or abs(p_score - a_score) >= threshold:
        source = "P" if p_score >= a_score else "A"
        role = proposer if source == "P" else adversary
    elif rule == "blind_close":
        source, role = "B", blind
    elif rule == "pair_close":
        source, role = "J", pair
    else:
        raise ValueError(rule)

    if role.get("label") not in VALID_LABELS:
        source = "P" if p_score >= a_score else "A"
        role = proposer if source == "P" else adversary
    return {
        "source": source,
        "label": int(role["label"]),
        "evidence": sorted(set(role.get("evidence", []))),
        "reason": role.get("reason", ""),
        "p_score": p_score,
        "a_score": a_score,
        "b_score": b_score,
        "score_margin": abs(p_score - a_score),
        "threshold": float(threshold),
        "rule": rule,
        "selector_p_probability": p_probability,
        "selector_confidence": selector_confidence,
    }
