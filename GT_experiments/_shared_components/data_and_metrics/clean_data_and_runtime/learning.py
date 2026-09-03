"""Calibrated NumPy-only belief and regularised action-value models."""

from __future__ import annotations

import math

import numpy as np


def softmax(values, temperature=1.0):
    keys = list(values)
    if not keys:
        return {}
    raw = np.asarray([float(values[key]) for key in keys], dtype=float)
    scaled = (raw - np.max(raw)) / max(float(temperature), 1e-6)
    exp = np.exp(np.clip(scaled, -60.0, 60.0))
    probabilities = exp / np.sum(exp)
    return {key: float(value) for key, value in zip(keys, probabilities)}


def choose_max(values):
    return max(sorted(values), key=lambda key: values[key])


class _Scaler:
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


class BeliefModel:
    def __init__(self, feature_names):
        self.feature_names = tuple(feature_names)

    def _matrix(self, feature_rows):
        return np.asarray([[float(row.get(name, 0.0)) for name in self.feature_names] for row in feature_rows])

    def fit(self, feature_rows, targets, steps=1200, learning_rate=0.05, l2=0.02):
        raw = self._matrix(feature_rows)
        self.scaler = _Scaler().fit(raw)
        matrix = self.scaler.transform(raw)
        matrix = np.column_stack([np.ones(len(matrix)), matrix])
        targets = np.asarray(targets, dtype=float)
        # Error probabilities are used as probabilities, not merely ranking
        # scores. V6's balanced loss inflated P(error), so V6.1 uses the real
        # training prevalence and then calibrates on out-of-fold predictions.
        sample_weight = np.ones(len(targets), dtype=float)
        self.weights = np.zeros(matrix.shape[1], dtype=float)
        self.calibration_intercept = 0.0
        self.calibration_slope = 1.0
        for _ in range(int(steps)):
            logits = np.clip(matrix @ self.weights, -30.0, 30.0)
            prediction = 1.0 / (1.0 + np.exp(-logits))
            gradient = matrix.T @ ((prediction - targets) * sample_weight) / len(targets)
            gradient[1:] += l2 * self.weights[1:]
            self.weights -= learning_rate * gradient
        return self

    def predict_raw(self, features):
        raw = self._matrix([features])
        vector = np.r_[1.0, self.scaler.transform(raw)[0]]
        logit = float(np.clip(vector @ self.weights, -30.0, 30.0))
        return 1.0 / (1.0 + math.exp(-logit))

    def calibrate_probability(self, probability):
        probability = min(max(float(probability), 1e-6), 1.0 - 1e-6)
        logit = math.log(probability / (1.0 - probability))
        calibrated = float(np.clip(
            self.calibration_intercept + self.calibration_slope * logit,
            -30.0,
            30.0,
        ))
        return 1.0 / (1.0 + math.exp(-calibrated))

    def predict(self, features):
        return self.calibrate_probability(self.predict_raw(features))

    def fit_calibrator(self, probabilities, targets, steps=800, learning_rate=0.03, l2=0.02):
        probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
        logits = np.log(probabilities / (1.0 - probabilities))
        targets = np.asarray(targets, dtype=float)
        weights = np.asarray([0.0, 1.0], dtype=float)
        matrix = np.column_stack([np.ones(len(logits)), logits])
        for _ in range(int(steps)):
            prediction = 1.0 / (1.0 + np.exp(-np.clip(matrix @ weights, -30.0, 30.0)))
            gradient = matrix.T @ (prediction - targets) / len(targets)
            gradient[1] += l2 * (weights[1] - 1.0)
            weights -= learning_rate * gradient
        self.calibration_intercept = float(weights[0])
        self.calibration_slope = float(weights[1])
        return self

    def to_dict(self):
        return {
            "kind": "logistic_belief",
            "feature_names": list(self.feature_names),
            "scaler": self.scaler.to_dict(),
            "weights": self.weights.tolist(),
            "calibration_intercept": self.calibration_intercept,
            "calibration_slope": self.calibration_slope,
        }

    @classmethod
    def from_dict(cls, value):
        obj = cls(value["feature_names"])
        obj.scaler = _Scaler.from_dict(value["scaler"])
        obj.weights = np.asarray(value["weights"], dtype=float)
        obj.calibration_intercept = float(value.get("calibration_intercept", 0.0))
        obj.calibration_slope = float(value.get("calibration_slope", 1.0))
        return obj


class ActionValueModel:
    def __init__(self, actions, feature_names, alpha=3.0):
        self.actions = tuple(actions)
        self.feature_names = tuple(feature_names)
        self.alpha = float(alpha)

    def _matrix(self, feature_rows):
        return np.asarray([[float(row.get(name, 0.0)) for name in self.feature_names] for row in feature_rows])

    def fit(self, examples):
        all_features = [example["features"] for example in examples]
        raw_all = self._matrix(all_features)
        self.scaler = _Scaler().fit(raw_all)
        self.weights = {}
        for action in self.actions:
            subset = [example for example in examples if example["action"] == action]
            if not subset:
                raise ValueError(f"No examples for action {action}")
            raw = self._matrix([example["features"] for example in subset])
            matrix = self.scaler.transform(raw)
            matrix = np.column_stack([np.ones(len(matrix)), matrix])
            targets = np.asarray([example["target"] for example in subset], dtype=float)
            sample_weights = np.asarray([example.get("weight", 1.0) for example in subset], dtype=float)
            weighted = matrix * np.sqrt(sample_weights)[:, None]
            weighted_y = targets * np.sqrt(sample_weights)
            penalty = np.eye(matrix.shape[1]) * self.alpha
            penalty[0, 0] = 0.0
            coefficients = np.linalg.solve(weighted.T @ weighted + penalty, weighted.T @ weighted_y)
            self.weights[action] = coefficients
        return self

    def predict(self, features):
        raw = self._matrix([features])
        vector = np.r_[1.0, self.scaler.transform(raw)[0]]
        return {action: float(vector @ self.weights[action]) for action in self.actions}

    def to_dict(self):
        value = {
            "kind": "ridge_action_value",
            "actions": list(self.actions),
            "feature_names": list(self.feature_names),
            "alpha": self.alpha,
            "scaler": self.scaler.to_dict(),
            "weights": {key: value.tolist() for key, value in self.weights.items()},
        }
        if hasattr(self, "cv_diagnostics"):
            value["cv_diagnostics"] = self.cv_diagnostics
        return value

    @classmethod
    def from_dict(cls, value):
        obj = cls(value["actions"], value["feature_names"], value["alpha"])
        obj.scaler = _Scaler.from_dict(value["scaler"])
        obj.weights = {key: np.asarray(weights, dtype=float) for key, weights in value["weights"].items()}
        obj.cv_diagnostics = value.get("cv_diagnostics", {})
        return obj


def _fold_for_group(group, folds):
    try:
        return int(group) % folds
    except (TypeError, ValueError):
        import hashlib

        digest = hashlib.sha256(str(group).encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % folds


def fit_action_value_cv(examples, actions, feature_names, alphas, folds=5):
    """Choose ridge strength by grouped training-only weighted prediction MSE."""
    groups = sorted({str(example.get("group", index)) for index, example in enumerate(examples)})
    if len(groups) < 2:
        model = ActionValueModel(actions, feature_names, float(alphas[0])).fit(examples)
        model.cv_diagnostics = {"selected_alpha": float(alphas[0]), "cv_mse": {}}
        return model
    folds = min(int(folds), len(groups))
    losses = {}
    for alpha in alphas:
        squared_error = 0.0
        total_weight = 0.0
        for fold in range(folds):
            train = [example for example in examples if _fold_for_group(example.get("group"), folds) != fold]
            held = [example for example in examples if _fold_for_group(example.get("group"), folds) == fold]
            if not train or not held:
                continue
            model = ActionValueModel(actions, feature_names, float(alpha)).fit(train)
            for example in held:
                prediction = model.predict(example["features"])[example["action"]]
                weight = float(example.get("weight", 1.0))
                squared_error += weight * (prediction - float(example["target"])) ** 2
                total_weight += weight
        losses[float(alpha)] = squared_error / max(total_weight, 1e-12)
    selected = min(sorted(losses), key=lambda alpha: losses[alpha])
    model = ActionValueModel(actions, feature_names, selected).fit(examples)
    model.cv_diagnostics = {
        "selected_alpha": selected,
        "cv_mse": {str(alpha): value for alpha, value in sorted(losses.items())},
        "folds": folds,
    }
    return model


def brier_score(probabilities, targets):
    return float(np.mean([(float(p) - float(y)) ** 2 for p, y in zip(probabilities, targets)])) if targets else 0.0


def expected_calibration_error(probabilities, targets, bins=10):
    if not targets:
        return 0.0
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=float)
    total = len(targets)
    value = 0.0
    for low in np.linspace(0.0, 1.0, bins, endpoint=False):
        high = low + 1.0 / bins
        mask = (probabilities >= low) & (probabilities < high if high < 1.0 else probabilities <= high)
        if np.any(mask):
            value += np.sum(mask) / total * abs(float(probabilities[mask].mean() - targets[mask].mean()))
    return float(value)
