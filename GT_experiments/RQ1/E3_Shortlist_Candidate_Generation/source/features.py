"""Gold-free gate features, including frozen shortlist score summaries."""

from __future__ import annotations

from game_theory_experiments_v7.features import POST_P_FEATURE_NAMES, proposer_features


EXTRA_NAMES = (
    "add_candidate_count", "remove_candidate_count", "add_top1", "add_top3_mean",
    "add_top_gap", "remove_top1", "remove_top3_mean", "remove_top_gap",
    "ranker_add_minus_remove",
)
FEATURE_NAMES = POST_P_FEATURE_NAMES + EXTRA_NAMES


def _summary(values):
    scores = [float(item["ranker_score"]) for item in values]
    return {
        "count": min(1.0, len(scores) / 5.0),
        "top1": scores[0] if scores else 0.0,
        "top3_mean": sum(scores[:3]) / len(scores[:3]) if scores else 0.0,
        "gap": scores[0] - scores[1] if len(scores) > 1 else (scores[0] if scores else 0.0),
    }


def gate_features(row):
    values = proposer_features(
        row["statement"], row["numbered_ruling"], row.get("p_view", {}),
        row.get("a_view", {}), row["proposer"], 0.5, 0.5,
    )
    lists = row["candidate_shortlists"]
    add = _summary(lists.get("A-COMPLETE", []))
    remove = _summary(lists.get("A-PRUNE", []))
    values.update({
        "add_candidate_count": add["count"],
        "remove_candidate_count": remove["count"],
        "add_top1": add["top1"], "add_top3_mean": add["top3_mean"],
        "add_top_gap": add["gap"], "remove_top1": remove["top1"],
        "remove_top3_mean": remove["top3_mean"], "remove_top_gap": remove["gap"],
        "ranker_add_minus_remove": add["top1"] - remove["top1"],
    })
    return values

