from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .config import FEATURE_DIM, RIDGE_ALPHA


TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")


def _bucket(token: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % dimension
    sign = 1.0 if digest[8] % 2 == 0 else -1.0
    return index, sign


def hashed_text(text: str, dimension: int = FEATURE_DIM) -> np.ndarray:
    vector = np.zeros(dimension, dtype=np.float64)
    tokens = [token.casefold() for token in TOKEN_RE.findall(str(text))]
    features = [f"u:{token}" for token in tokens]
    features.extend(f"b:{left}_{right}" for left, right in zip(tokens, tokens[1:]))
    for feature in features:
        index, sign = _bucket(feature, dimension)
        vector[index] += sign
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0.0 else vector


def _base_public_text(cell: Mapping) -> str:
    return f"{cell.get('statement', '')}\n{cell.get('numbered_ruling', '')}"


def p_features(cell: Mapping, dimension: int = FEATURE_DIM) -> np.ndarray:
    """Pre-P features: claim/evidence only; no generated report or gold."""

    text = _base_public_text(cell)
    base = hashed_text(text, dimension)
    words = TOKEN_RE.findall(str(cell.get("statement", "")))
    evidence_lines = [line for line in str(cell.get("numbered_ruling", "")).splitlines() if line.strip()]
    structured = np.array([
        1.0,
        min(len(words), 80) / 80.0,
        min(len(evidence_lines), 50) / 50.0,
        float(bool(re.search(r"\b(and|but|while|whereas)\b", str(cell.get("statement", "")), re.I))),
        float(bool(re.search(r"\d", str(cell.get("statement", ""))))),
    ])
    return np.concatenate([base, structured])


def a_features(cell: Mapping, dimension: int = FEATURE_DIM) -> np.ndarray:
    """Post-P features: public context plus the observable P report."""

    proposer = cell.get("proposer") or {}
    text = (
        _base_public_text(cell)
        + "\nP_REASON "
        + str(proposer.get("reason", ""))
    )
    base = hashed_text(text, dimension)
    label = int(proposer.get("label", -1))
    structured = np.array([
        1.0,
        float(label == 0),
        float(label == 1),
        float(label == 2),
        min(len(proposer.get("evidence", [])), 20) / 20.0,
        min(len(TOKEN_RE.findall(str(proposer.get("reason", "")))), 80) / 80.0,
        float(bool(proposer.get("parsed_ok"))),
    ])
    return np.concatenate([base, structured])


@dataclass
class RidgeValueModel:
    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    alpha: float

    @classmethod
    def fit(cls, features: Sequence[np.ndarray], targets: Sequence[float], alpha: float = RIDGE_ALPHA):
        if not features or len(features) != len(targets):
            raise ValueError("features and targets must be non-empty and aligned")
        x = np.vstack(features).astype(np.float64)
        y = np.asarray(targets, dtype=np.float64)
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1.0e-8] = 1.0
        z = (x - mean) / scale
        # Intercept is represented explicitly and is not regularised.
        design = np.column_stack([np.ones(len(z)), z])
        penalty = np.eye(design.shape[1], dtype=np.float64) * float(alpha)
        penalty[0, 0] = 0.0
        weights = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y
        return cls(weights=weights, mean=mean, scale=scale, alpha=float(alpha))

    def predict_one(self, features: np.ndarray) -> float:
        z = (np.asarray(features, dtype=np.float64) - self.mean) / self.scale
        return float(self.weights[0] + z @ self.weights[1:])

    def to_dict(self) -> dict:
        return {
            "weights": self.weights.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "alpha": self.alpha,
        }

    @classmethod
    def from_dict(cls, value: Mapping):
        return cls(
            weights=np.asarray(value["weights"], dtype=np.float64),
            mean=np.asarray(value["mean"], dtype=np.float64),
            scale=np.asarray(value["scale"], dtype=np.float64),
            alpha=float(value["alpha"]),
        )


def save_models(path: str | Path, models: Mapping[str, RidgeValueModel], metadata: Mapping | None = None):
    value = {
        "schema_version": "v15-ridge-value-model-1",
        "models": {name: model.to_dict() for name, model in models.items()},
        "metadata": dict(metadata or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def load_models(path: str | Path) -> tuple[dict[str, RidgeValueModel], dict]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return (
        {name: RidgeValueModel.from_dict(model) for name, model in value["models"].items()},
        dict(value.get("metadata") or {}),
    )


def stable_fold(claim_key: str, folds: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{claim_key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % int(folds)


def mean(values: Iterable[float]) -> float:
    values = list(map(float, values))
    return sum(values) / len(values) if values else 0.0
