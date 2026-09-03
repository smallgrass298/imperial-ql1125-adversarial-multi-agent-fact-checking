"""Linear TF-IDF contextual value models for strategy selection."""

from __future__ import annotations

import math

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge


class StrategyValueRouter:
    """One linear value regressor per available reasoning strategy."""

    def __init__(self, strategies, max_features=7000, alpha=8.0):
        self.strategies = tuple(strategies)
        self.max_features = int(max_features)
        self.alpha = float(alpha)
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.models = {}
        self.training_summary = {}

    def fit(self, examples):
        examples = list(examples)
        if not examples:
            raise ValueError("No router training examples")
        contexts = [example["context"] for example in examples]
        self.vectorizer.fit(contexts)
        for strategy in self.strategies:
            subset = [
                example
                for example in examples
                if example["strategy"] == strategy
            ]
            if len(subset) < 8:
                raise ValueError(
                    f"Too few examples for {strategy}: {len(subset)}"
                )
            matrix = self.vectorizer.transform(
                [example["context"] for example in subset]
            )
            targets = np.asarray(
                [float(example["target"]) for example in subset]
            )
            weights = np.asarray(
                [float(example.get("weight", 1.0)) for example in subset]
            )
            model = Ridge(alpha=self.alpha, solver="lsqr")
            model.fit(matrix, targets, sample_weight=weights)
            predicted = model.predict(matrix)
            rmse = float(np.sqrt(np.mean((predicted - targets) ** 2)))
            self.models[strategy] = model
            self.training_summary[strategy] = {
                "n": len(subset),
                "target_mean": float(np.mean(targets)),
                "target_std": float(np.std(targets)),
                "train_rmse": rmse,
            }
        return self

    def predict_values(self, context):
        matrix = self.vectorizer.transform([context])
        return {
            strategy: float(self.models[strategy].predict(matrix)[0])
            for strategy in self.strategies
        }

    def choose(self, context):
        values = self.predict_values(context)
        strategy = max(self.strategies, key=lambda name: values[name])
        return strategy, values

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        value = joblib.load(path)
        if not isinstance(value, cls):
            raise TypeError(f"Unexpected router object: {type(value)}")
        return value
