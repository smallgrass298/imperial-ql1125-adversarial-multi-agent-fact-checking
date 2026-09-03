"""Small dependency-free validation metrics and strategy diagnostics."""

from __future__ import annotations

from collections import Counter
from math import isnan


def _mean(values):
    values = [0.0 if isnan(float(value)) else float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def macro_f1(gold, predicted):
    scores = []
    for label in (0, 1, 2):
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return sum(scores) / 3.0


def evaluate(selected):
    gold = [row["true_label"] for row in selected]
    predicted = [row["outcome"]["final"]["label"] for row in selected]
    finals = [row["outcome"]["final"] for row in selected]
    return {
        "n": len(selected),
        "accuracy": (
            sum(g == p for g, p in zip(gold, predicted)) / len(gold)
            if gold
            else 0.0
        ),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": _mean(
            [role["evidence_precision"] for role in finals]
        ),
        "evidence_recall": _mean([role["evidence_recall"] for role in finals]),
        "evidence_f1": _mean([role["evidence_f1"] for role in finals]),
        "fever_joint": _mean(
            [float(row["outcome"]["fever_ok"]) for row in selected]
        ),
        "p_strategy_counts": dict(
            Counter(row["p_strategy"] for row in selected)
        ),
        "a_strategy_counts": dict(
            Counter(row["a_strategy"] for row in selected)
        ),
        "source_counts": dict(
            Counter(row["outcome"]["decision"]["source"] for row in selected)
        ),
    }
