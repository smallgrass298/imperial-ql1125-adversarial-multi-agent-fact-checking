"""Observable post-audit features; no gold label/evidence is included."""

from __future__ import annotations

from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling, tokens
from game_theory_experiments_v8_4_candidate_ranker.features import (
    FEATURE_NAMES as CANDIDATE_NAMES,
    candidate_features,
)
from game_theory_experiments_v8_5_shortlist_game.features import (
    FEATURE_NAMES as PRE_NAMES,
    gate_features,
)


EXTRA_NAMES = (
    "audit_proposed", "audit_protocol_valid", "audit_reason_tokens",
    "candidate_rank_fraction", "candidate_ranker_score", "candidate_top_gap",
    "audit_reason_claim_overlap", "audit_reason_candidate_overlap",
    "audit_reason_p_reason_overlap", "verifier_called", "verifier_parsed",
    "verifier_supported", "verifier_necessary", "verifier_accepted",
    "verifier_reason_tokens", "verifier_reason_candidate_overlap",
)
FEATURE_NAMES = PRE_NAMES + tuple(f"edit_{name}" for name in CANDIDATE_NAMES) + EXTRA_NAMES


def _words(text):
    return {word for word in tokens(text) if len(word) > 2}


def _overlap(left, right):
    left, right = _words(left), _words(right)
    return len(left & right) / max(1, len(right))


def post_features(row):
    values = gate_features(row)
    action = row["a_action"]
    a = row["adversary"]
    j = row.get("arbiter") or {}
    shortlist = row["candidate_shortlists"].get(action, [])
    selected_index = a.get("selected_index")
    selected = next((item for item in shortlist if item.get("index") == selected_index), None)
    sentences = dict(parse_numbered_ruling(row["numbered_ruling"]))
    candidate_text = sentences.get(selected_index, "") if selected_index is not None else ""
    if selected_index is not None:
        edit = candidate_features(row, int(selected_index))
    else:
        edit = {name: 0.0 for name in CANDIDATE_NAMES}
    values.update({f"edit_{name}": float(edit[name]) for name in CANDIDATE_NAMES})
    rank = next((position for position, item in enumerate(shortlist, 1) if item.get("index") == selected_index), 0)
    scores = [float(item.get("ranker_score", 0.0)) for item in shortlist]
    selected_score = float(selected.get("ranker_score", 0.0)) if selected else 0.0
    reason = a.get("reason", "")
    verifier_reason = j.get("reason", "")
    values.update({
        "audit_proposed": float(a.get("audit_decision") == "PROPOSE"),
        "audit_protocol_valid": float(bool(a.get("protocol_valid"))),
        "audit_reason_tokens": min(1.0, len(tokens(reason)) / 60.0),
        "candidate_rank_fraction": rank / max(1, len(shortlist)),
        "candidate_ranker_score": selected_score,
        "candidate_top_gap": (scores[0] - selected_score) if scores and selected else 0.0,
        "audit_reason_claim_overlap": _overlap(reason, row["statement"]),
        "audit_reason_candidate_overlap": _overlap(reason, candidate_text),
        "audit_reason_p_reason_overlap": _overlap(reason, row["proposer"].get("reason", "")),
        "verifier_called": float(bool(row.get("arbiter"))),
        "verifier_parsed": float(bool(j.get("parsed_ok"))),
        "verifier_supported": float(j.get("proposal_supported") == "YES"),
        "verifier_necessary": float(j.get("proposal_necessary") == "YES"),
        "verifier_accepted": float(bool(j.get("accepted"))),
        "verifier_reason_tokens": min(1.0, len(tokens(verifier_reason)) / 60.0),
        "verifier_reason_candidate_overlap": _overlap(verifier_reason, candidate_text),
    })
    return values

