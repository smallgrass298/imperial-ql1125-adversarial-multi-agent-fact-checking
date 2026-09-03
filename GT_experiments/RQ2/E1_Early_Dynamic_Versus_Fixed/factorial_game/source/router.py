"""Absolute, relative, and pairwise linear strategy learners."""

from __future__ import annotations

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


class ContextEncoder:
    def __init__(self, max_features=12000, feature_mode="tfidf_structured"):
        self.max_features = int(max_features)
        self.feature_mode = feature_mode
        self.text = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.numeric = DictVectorizer(sparse=True)
        self.scaler = StandardScaler(with_mean=False)

    def fit(self, examples):
        examples = list(examples)
        self.text.fit([row["context"] for row in examples])
        if self.feature_mode != "tfidf":
            numeric = self.numeric.fit_transform(
                [row.get("features", {}) for row in examples]
            )
            self.scaler.fit(numeric)
        return self

    def transform(self, examples):
        examples = list(examples)
        blocks = [self.text.transform([row["context"] for row in examples])]
        if self.feature_mode != "tfidf":
            numeric = self.numeric.transform(
                [row.get("features", {}) for row in examples]
            )
            blocks.append(self.scaler.transform(numeric))
        if (
            self.feature_mode == "tfidf_structured_embedding"
            and examples
            and "embedding" in examples[0]
        ):
            blocks.append(
                sparse.csr_matrix(
                    np.asarray([row["embedding"] for row in examples], dtype=float)
                )
            )
        return sparse.hstack(blocks, format="csr")


class StrategyRouter:
    """One Ridge model per strategy, with absolute or within-group targets."""

    def __init__(
        self,
        strategies,
        mode="relative",
        feature_mode="tfidf_structured",
        alpha=8.0,
        max_features=12000,
    ):
        if mode not in {"absolute", "relative"}:
            raise ValueError(mode)
        self.strategies = tuple(strategies)
        self.mode = mode
        self.encoder = ContextEncoder(max_features, feature_mode)
        self.alpha = float(alpha)
        self.models = {}
        self.training_summary = {}

    def fit(self, examples):
        examples = [dict(row) for row in examples]
        if self.mode == "relative":
            means = {}
            groups = {}
            for row in examples:
                groups.setdefault(row["group"], []).append(float(row["target"]))
            means = {key: float(np.mean(values)) for key, values in groups.items()}
            for row in examples:
                row["fit_target"] = float(row["target"]) - means[row["group"]]
        else:
            for row in examples:
                row["fit_target"] = float(row["target"])
        self.encoder.fit(examples)
        for strategy in self.strategies:
            subset = [row for row in examples if row["strategy"] == strategy]
            matrix = self.encoder.transform(subset)
            targets = np.asarray([row["fit_target"] for row in subset])
            weights = np.asarray([row.get("weight", 1.0) for row in subset])
            model = Ridge(alpha=self.alpha, solver="lsqr")
            model.fit(matrix, targets, sample_weight=weights)
            predicted = model.predict(matrix)
            self.models[strategy] = model
            self.training_summary[strategy] = {
                "n": len(subset),
                "target_mean": float(np.mean(targets)),
                "target_std": float(np.std(targets)),
                "train_rmse": float(np.sqrt(np.mean((predicted - targets) ** 2))),
            }
        return self

    def predict_values(self, context, features, embedding=None):
        row = {"context": context, "features": features}
        if embedding is not None:
            row["embedding"] = embedding
        matrix = self.encoder.transform([row])
        return {
            strategy: float(self.models[strategy].predict(matrix)[0])
            for strategy in self.strategies
        }

    def choose(self, context, features, embedding=None):
        values = self.predict_values(context, features, embedding)
        return max(self.strategies, key=values.get), values

    def save(self, path):
        joblib.dump(self, path)


class PairwiseStrategyRouter:
    """Linear learning-to-rank model over within-context strategy pairs."""

    def __init__(
        self,
        strategies,
        feature_mode="tfidf_structured",
        c=1.0,
        max_features=12000,
    ):
        self.strategies = tuple(strategies)
        self.strategy_index = {
            strategy: index for index, strategy in enumerate(self.strategies)
        }
        self.encoder = ContextEncoder(max_features, feature_mode)
        self.c = float(c)
        self.model = LogisticRegression(
            C=self.c,
            solver="liblinear",
            fit_intercept=False,
            max_iter=2000,
        )
        self.training_summary = {}

    def _psi(self, matrix, strategy):
        index = self.strategy_index[strategy]
        blocks = [
            sparse.csr_matrix(matrix.shape)
            for _ in self.strategies
        ]
        blocks[index] = matrix
        one_hot = sparse.csr_matrix(
            ([1.0], ([0], [index])),
            shape=(1, len(self.strategies)),
        )
        return sparse.hstack(blocks + [one_hot], format="csr")

    def fit(self, examples):
        examples = [dict(row) for row in examples]
        self.encoder.fit(examples)
        groups = {}
        for row in examples:
            groups.setdefault(row["group"], []).append(row)
        rows = []
        labels = []
        weights = []
        pair_count = 0
        for values in groups.values():
            for left_index, left in enumerate(values):
                for right in values[left_index + 1 :]:
                    delta = float(left["target"]) - float(right["target"])
                    if abs(delta) <= 1e-12:
                        continue
                    base = self.encoder.transform([left])
                    difference = (
                        self._psi(base, left["strategy"])
                        - self._psi(base, right["strategy"])
                    )
                    positive = delta > 0
                    rows.extend((difference, -difference))
                    labels.extend((int(positive), int(not positive)))
                    weight = min(
                        float(left.get("weight", 1.0)),
                        float(right.get("weight", 1.0)),
                    )
                    weights.extend((weight, weight))
                    pair_count += 1
        matrix = sparse.vstack(rows, format="csr")
        self.model.fit(matrix, np.asarray(labels), sample_weight=np.asarray(weights))
        self.training_summary = {
            "groups": len(groups),
            "preference_pairs": pair_count,
            "training_accuracy": float(
                np.mean(self.model.predict(matrix) == np.asarray(labels))
            ),
        }
        return self

    def predict_values(self, context, features, embedding=None):
        row = {"context": context, "features": features}
        if embedding is not None:
            row["embedding"] = embedding
        base = self.encoder.transform([row])
        coefficient = self.model.coef_.reshape(-1)
        return {
            strategy: float((self._psi(base, strategy) @ coefficient)[0])
            for strategy in self.strategies
        }

    def choose(self, context, features, embedding=None):
        values = self.predict_values(context, features, embedding)
        return max(self.strategies, key=values.get), values

    def save(self, path):
        joblib.dump(self, path)
