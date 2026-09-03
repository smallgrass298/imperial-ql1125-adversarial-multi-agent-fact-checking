"""NumPy-only benefit classifier and within-claim pairwise ranker."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from game_theory_experiments_v6_1.learning import BeliefModel


class Scaler:
    def fit(self, matrix):
        matrix = np.asarray(matrix, dtype=float)
        self.mean = matrix.mean(axis=0)
        self.scale = matrix.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        return self

    def transform(self, matrix):
        return (np.asarray(matrix, dtype=float) - self.mean) / self.scale

    def to_dict(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, value):
        obj = cls()
        obj.mean = np.asarray(value["mean"], dtype=float)
        obj.scale = np.asarray(value["scale"], dtype=float)
        return obj


class PairwiseRanker:
    def __init__(self, feature_names, alpha=30.0):
        self.feature_names = tuple(feature_names)
        self.alpha = float(alpha)

    def _vector(self, features):
        return np.asarray([float(features.get(name, 0.0)) for name in self.feature_names])

    def fit(self, examples):
        raw = np.asarray([self._vector(row["features"]) for row in examples])
        self.scaler = Scaler().fit(raw)
        scaled = self.scaler.transform(raw)
        grouped = defaultdict(list)
        for position, row in enumerate(examples):
            grouped[row["group"]].append((position, float(row["target"])))
        pair_keys = set()
        pairs = []
        for rows in grouped.values():
            ordered = sorted(rows, key=lambda value: (value[1], value[0]))
            if len(ordered) < 2:
                continue
            best = ordered[-1]
            for lower in ordered[:-1]:
                if best[1] - lower[1] > 1e-12:
                    pair_keys.add((best[0], lower[0]))
            for lower, higher in zip(ordered, ordered[1:]):
                if higher[1] - lower[1] > 1e-12:
                    pair_keys.add((higher[0], lower[0]))
            positive = [value for value in ordered if value[1] > 1e-12]
            nonpositive = [value for value in ordered if value[1] <= 1e-12]
            for higher in positive:
                for lower in nonpositive:
                    pair_keys.add((higher[0], lower[0]))
        for higher, lower in pair_keys:
            delta = float(examples[higher]["target"] - examples[lower]["target"])
            vector = scaled[higher] - scaled[lower]
            weight = min(8.0, 1.0 + 12.0 * abs(delta))
            pairs.append((vector, delta, weight))
            pairs.append((-vector, -delta, weight))
        if not pairs:
            self.weights = np.zeros(len(self.feature_names), dtype=float)
            self.pair_count = 0
            return self
        matrix = np.asarray([row[0] for row in pairs], dtype=float)
        targets = np.asarray([row[1] for row in pairs], dtype=float)
        weights = np.sqrt(np.asarray([row[2] for row in pairs], dtype=float))
        weighted = matrix * weights[:, None]
        weighted_targets = targets * weights
        penalty = np.eye(matrix.shape[1]) * self.alpha
        self.weights = np.linalg.solve(
            weighted.T @ weighted + penalty,
            weighted.T @ weighted_targets,
        )
        self.pair_count = len(pairs)
        return self

    def predict(self, features):
        vector = self.scaler.transform([self._vector(features)])[0]
        return float(vector @ self.weights)

    def to_dict(self):
        return {
            "kind": "within_claim_pairwise_ridge",
            "feature_names": list(self.feature_names),
            "alpha": self.alpha,
            "scaler": self.scaler.to_dict(),
            "weights": self.weights.tolist(),
            "pair_count": self.pair_count,
        }

    @classmethod
    def from_dict(cls, value):
        obj = cls(value["feature_names"], value["alpha"])
        obj.scaler = Scaler.from_dict(value["scaler"])
        obj.weights = np.asarray(value["weights"], dtype=float)
        obj.pair_count = int(value.get("pair_count", 0))
        return obj


class TwoStageActionModel:
    def __init__(self, feature_names, pairwise_alpha=30.0):
        self.feature_names = tuple(feature_names)
        self.ranker = PairwiseRanker(feature_names, pairwise_alpha)
        self.benefit = BeliefModel(feature_names)

    def fit(self, examples, benefit_steps=1000, benefit_l2=0.04):
        self.ranker.fit(examples)
        self.benefit.fit(
            [row["features"] for row in examples],
            [float(row["target"] > 1e-12) for row in examples],
            steps=benefit_steps, learning_rate=0.04, l2=benefit_l2,
        )
        return self

    def predict(self, features):
        return {
            "benefit_probability": self.benefit.predict(features),
            "pairwise_rank_score": self.ranker.predict(features),
        }

    def to_dict(self):
        return {
            "kind": "two_stage_benefit_pairwise",
            "feature_names": list(self.feature_names),
            "benefit": self.benefit.to_dict(),
            "ranker": self.ranker.to_dict(),
        }

    @classmethod
    def from_dict(cls, value):
        obj = cls(value["feature_names"], value["ranker"]["alpha"])
        obj.benefit = BeliefModel.from_dict(value["benefit"])
        obj.ranker = PairwiseRanker.from_dict(value["ranker"])
        return obj
