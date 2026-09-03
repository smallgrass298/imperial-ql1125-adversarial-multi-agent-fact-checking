"""Load the frozen V8.4 ranker and construct observable candidate lists."""

from __future__ import annotations

import json
from pathlib import Path

from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling
from game_theory_experiments_v6_1.learning import ActionValueModel
from game_theory_experiments_v8_4_candidate_ranker.features import candidate_features

from .config import RANKER_ARTIFACT, SHORTLIST_SIZES


def load_ranker(path=RANKER_ARTIFACT):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return ActionValueModel.from_dict(value["model"]), value.get("schema_version", "unknown")


def rank_shortlists(row, model):
    sentences = dict(parse_numbered_ruling(row["numbered_ruling"]))
    p_evidence = set(row["proposer"].get("evidence", []))
    visible = set(row["visible_evidence_indices"])
    output = {}
    for action, ranker_action, indices in (
        ("A-COMPLETE", "ADD", sorted(visible - p_evidence)),
        ("A-PRUNE", "REMOVE", sorted(p_evidence) if len(p_evidence) > 1 else []),
    ):
        ranked = []
        for index in indices:
            score = model.predict(candidate_features(row, index))[ranker_action]
            ranked.append((float(score), int(index)))
        ranked.sort(reverse=True)
        output[action] = [
            {
                "candidate_id": f"C{position}", "index": index,
                "ranker_score": score, "text": sentences.get(index, ""),
            }
            for position, (score, index) in enumerate(
                ranked[: SHORTLIST_SIZES[action]], 1
            )
        ]
    return output


def render_current_evidence(row):
    sentences = dict(parse_numbered_ruling(row["numbered_ruling"]))
    return "\n".join(
        f"[{index}] {sentences.get(index, '')}"
        for index in row["proposer"].get("evidence", [])
    ) or "(none)"


def render_candidates(candidates):
    return "\n".join(
        f"{item['candidate_id']} -> [{item['index']}] {item['text']}"
        for item in candidates
    ) or "(no candidates)"


def compact(shortlists):
    return {
        action: [
            {key: value for key, value in item.items() if key != "text"}
            for item in values
        ]
        for action, values in shortlists.items()
    }

