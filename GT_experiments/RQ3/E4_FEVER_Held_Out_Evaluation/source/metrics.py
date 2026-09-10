"""Binary label and multi-reference FEVER metrics."""

from __future__ import annotations


def evidence_prf_best_set(predicted, gold_sets):
    predicted = set(map(int, predicted))
    best = (0.0, 0.0, 0.0)
    for gold in gold_sets:
        gold = set(map(int, gold))
        overlap = len(predicted & gold)
        precision = overlap / len(predicted) if predicted else 0.0
        recall = overlap / len(gold) if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[2]:
            best = (precision, recall, f1)
    return best


def fever_correct(label, gold_label, evidence, gold_sets):
    evidence = set(map(int, evidence))
    return int(label) == int(gold_label) and any(
        set(map(int, gold)).issubset(evidence) for gold in gold_sets
    )


def macro_f1(gold, predicted):
    scores = []
    for label in (0, 1):
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return sum(scores) / 2.0
