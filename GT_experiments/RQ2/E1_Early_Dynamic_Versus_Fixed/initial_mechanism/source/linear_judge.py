"""Non-negative linear report scorer learned from train-split feedback."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from sklearn.metrics import f1_score

from .config import VALID_LABELS
from .features import LINEAR_FEATURE_NAMES


class LinearJudge:
    def __init__(self, weights=None, threshold=0.08):
        equal = 1.0 / len(LINEAR_FEATURE_NAMES)
        self.weights = weights or {
            name: equal for name in LINEAR_FEATURE_NAMES
        }
        self.threshold = float(threshold)
        self.fit_summary = {}

    def score(self, features):
        return sum(
            float(self.weights.get(name, 0.0)) * float(features[name])
            for name in LINEAR_FEATURE_NAMES
        )

    def fit_weights(self, feature_rows, targets):
        matrix = np.asarray(
            [
                [float(row[name]) for name in LINEAR_FEATURE_NAMES]
                for row in feature_rows
            ],
            dtype=float,
        )
        targets = np.asarray(targets, dtype=float)
        raw, residual = nnls(matrix, targets)
        total = float(raw.sum())
        if total <= 0:
            raw = np.ones(len(LINEAR_FEATURE_NAMES), dtype=float)
            total = float(raw.sum())
        raw /= total
        self.weights = {
            name: float(weight)
            for name, weight in zip(LINEAR_FEATURE_NAMES, raw)
        }
        predicted = matrix @ raw
        self.fit_summary = {
            "n_reports": int(len(targets)),
            "rmse": float(np.sqrt(np.mean((predicted - targets) ** 2))),
            "nnls_residual": float(residual),
        }
        return self

    def decide(self, proposer, adversary, assessment, p_features, a_features):
        p_score = self.score(p_features)
        a_score = self.score(a_features)
        p_label = proposer["label"]
        a_label = adversary["label"]
        independent = assessment.get("independent_label", -1)

        if p_label == a_label and p_label in VALID_LABELS:
            source = "P" if p_score >= a_score else "A"
        elif abs(p_score - a_score) >= self.threshold:
            source = "P" if p_score > a_score else "A"
        elif independent in VALID_LABELS:
            source = "J"
        else:
            source = "P" if p_score >= a_score else "A"

        if source == "P":
            label = p_label
            evidence = list(proposer["evidence"])
            reason = proposer["reason"]
        elif source == "A":
            label = a_label
            evidence = list(adversary["evidence"])
            reason = adversary["reason"]
        else:
            label = independent
            evidence = list(assessment.get("independent_evidence", []))
            reason = assessment.get("reason", "")
        return {
            "source": source,
            "label": label if label in VALID_LABELS else 2,
            "evidence": sorted(set(evidence)),
            "reason": reason,
            "p_score": p_score,
            "a_score": a_score,
            "score_margin": abs(p_score - a_score),
            "threshold": self.threshold,
        }

    def tune_threshold(self, decision_rows):
        best = None
        for threshold in np.linspace(0.0, 0.30, 31):
            self.threshold = float(threshold)
            predicted = []
            gold = []
            for row in decision_rows:
                result = self.decide(
                    row["proposer"],
                    row["adversary"],
                    row["assessment"],
                    row["p_features"],
                    row["a_features"],
                )
                predicted.append(result["label"])
                gold.append(row["true_label"])
            macro = float(
                f1_score(gold, predicted, average="macro", zero_division=0)
            )
            accuracy = float(np.mean(np.asarray(gold) == np.asarray(predicted)))
            candidate = (macro, accuracy, -float(threshold))
            if best is None or candidate > best[0]:
                best = (candidate, float(threshold))
        self.threshold = best[1]
        self.fit_summary["selected_threshold"] = self.threshold
        self.fit_summary["threshold_train_macro_f1"] = best[0][0]
        self.fit_summary["threshold_train_accuracy"] = best[0][1]
        return self

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "weights": self.weights,
                    "threshold": self.threshold,
                    "fit_summary": self.fit_summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(value["weights"], value["threshold"])
        model.fit_summary = value.get("fit_summary", {})
        return model
