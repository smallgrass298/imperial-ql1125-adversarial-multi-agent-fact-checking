"""Gold-free, interpretable features aimed at label, missing, and noisy evidence errors."""

from __future__ import annotations

import itertools

from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling, tokens
from game_theory_experiments_v7.features import BELIEF_FEATURE_NAMES as V7_BELIEF_NAMES
from game_theory_experiments_v7.features import proposer_features


EXTRA_FEATURE_NAMES = (
    "p_evidence_pair_overlap", "p_low_relevance_fraction", "unselected_high_relevance_fraction",
    "claim_token_uncovered_fraction", "p_evidence_density",
    "p_label_error_belief", "p_missing_error_belief", "p_noisy_error_belief",
)
FEATURE_NAMES = tuple(name for name in V7_BELIEF_NAMES if name not in {
    "p_label_error_belief", "p_evidence_error_belief"
}) + EXTRA_FEATURE_NAMES
BELIEF_FEATURE_NAMES = tuple(name for name in FEATURE_NAMES if not name.endswith("_belief"))


def _jaccard(left, right):
    left, right = set(tokens(left)), set(tokens(right))
    return len(left & right) / len(left | right) if left | right else 0.0


def audit_features(row, label_belief=0.5, missing_belief=0.5, noisy_belief=0.5):
    p = row["proposer"]
    values = proposer_features(
        row["statement"], row["numbered_ruling"], row["p_view"], row["a_view"],
        p, label_belief, missing_belief,
    )
    values.pop("p_label_error_belief", None)
    values.pop("p_evidence_error_belief", None)
    sentences = dict(parse_numbered_ruling(row["numbered_ruling"]))
    claim = {word for word in tokens(row["statement"]) if len(word) > 2}
    selected = [sentences[index] for index in p.get("evidence", []) if index in sentences]
    pairs = list(itertools.combinations(selected, 2))
    overlap = sum(_jaccard(a, b) for a, b in pairs) / len(pairs) if pairs else 0.0
    relevance = {
        index: len(claim & set(tokens(text))) / max(1, len(claim))
        for index, text in sentences.items()
    }
    p_indices = set(p.get("evidence", []))
    p_rel = [relevance[index] for index in p_indices if index in relevance]
    threshold = 0.08
    uncovered = claim - set(tokens(" ".join(selected)))
    values.update({
        "p_evidence_pair_overlap": overlap,
        "p_low_relevance_fraction": sum(value < threshold for value in p_rel) / len(p_rel) if p_rel else 0.0,
        "unselected_high_relevance_fraction": sum(index not in p_indices and value >= threshold for index, value in relevance.items()) / max(1, len(relevance)),
        "claim_token_uncovered_fraction": len(uncovered) / max(1, len(claim)),
        "p_evidence_density": len(p_indices) / max(1, len(sentences)),
        "p_label_error_belief": float(label_belief),
        "p_missing_error_belief": float(missing_belief),
        "p_noisy_error_belief": float(noisy_belief),
    })
    return values

