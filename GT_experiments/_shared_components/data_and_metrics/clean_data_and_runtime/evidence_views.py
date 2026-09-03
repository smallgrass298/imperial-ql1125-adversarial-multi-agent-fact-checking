"""Gold-free, role-conditioned evidence retrieval for incomplete information."""

from __future__ import annotations

import math
import re
from collections import Counter

from .config import DEFAULT_VIEW


TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
LINE_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")
NEGATION_CUES = {
    "not", "no", "never", "none", "false", "incorrect", "however",
    "but", "despite", "although", "denied", "without", "only",
}
BOUNDARY_CUES = {
    "all", "every", "never", "only", "more", "less", "before", "after",
    "first", "last", "exactly", "percent", "million", "billion",
}


def tokens(text):
    return TOKEN_RE.findall(str(text).lower())


def parse_numbered_ruling(numbered_ruling):
    rows = []
    for line in str(numbered_ruling).splitlines():
        match = LINE_RE.match(line.strip())
        if match:
            rows.append((int(match.group(1)), match.group(2).strip()))
    return rows


def render_view(rows, indices):
    selected = set(indices)
    return "\n".join(f"[{index}] {text}" for index, text in rows if index in selected)


def _idf(rows):
    documents = [set(tokens(text)) for _, text in rows]
    counts = Counter(token for document in documents for token in document)
    n = max(1, len(documents))
    return {token: math.log((n + 1) / (count + 1)) + 1.0 for token, count in counts.items()}


def _relevance(query_tokens, sentence, idf):
    sentence_tokens = set(tokens(sentence))
    if not sentence_tokens:
        return 0.0
    query = set(query_tokens)
    shared = query & sentence_tokens
    numerator = sum(idf.get(token, 1.0) for token in shared)
    denominator = sum(idf.get(token, 1.0) for token in query) or 1.0
    return numerator / denominator


def _jaccard(left, right):
    left, right = set(tokens(left)), set(tokens(right))
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _mmr_select(rows, base_scores, limit, forced=()):
    by_index = dict(rows)
    chosen = [index for index in forced if index in by_index]
    candidates = {index for index, _ in rows} - set(chosen)
    while candidates and len(chosen) < limit:
        def score(index):
            diversity_penalty = max(
                (_jaccard(by_index[index], by_index[other]) for other in chosen),
                default=0.0,
            )
            return float(base_scores.get(index, 0.0)) - 0.20 * diversity_penalty

        best = max(candidates, key=lambda index: (score(index), -index))
        chosen.append(best)
        candidates.remove(best)
    return tuple(sorted(chosen))


def proposer_view(statement, numbered_ruling, limit=None):
    """Return P's complete non-leaking pool, preserving A3 input coverage."""
    if limit is None:
        limit = DEFAULT_VIEW.proposer_sentences
    rows = parse_numbered_ruling(numbered_ruling)
    idf = _idf(rows)
    query = tokens(statement)
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", str(statement)))
    scores = {}
    for index, sentence in rows:
        score = _relevance(query, sentence, idf)
        sentence_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", sentence))
        if numbers & sentence_numbers:
            score += 0.20
        if set(query) & BOUNDARY_CUES & set(tokens(sentence)):
            score += 0.08
        scores[index] = score
    selected = (
        tuple(index for index, _ in rows)
        if not limit or limit >= len(rows)
        else _mmr_select(rows, scores, min(limit, len(rows)))
    )
    return {
        "kind": "complete_proof_board",
        "indices": list(selected),
        "numbered_text": render_view(rows, selected),
        "pool_size": len(rows),
        "mean_relevance": (
            sum(scores[index] for index in selected) / len(selected)
            if selected else 0.0
        ),
    }


def adversary_view(statement, numbered_ruling, proposer, limit=None):
    """Retrieve a challenge view using P's public report but no hidden P action."""
    limit = limit or DEFAULT_VIEW.adversary_sentences
    rows = parse_numbered_ruling(numbered_ruling)
    idf = _idf(rows)
    public_text = f"{statement} {proposer.get('reason', '')}"
    query = tokens(public_text)
    p_indices = tuple(proposer.get("evidence", []))
    forced = p_indices[: DEFAULT_VIEW.min_shared_sentences]
    scores = {}
    statement_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", str(statement)))
    for index, sentence in rows:
        sentence_tokens = set(tokens(sentence))
        score = _relevance(query, sentence, idf)
        if sentence_tokens & NEGATION_CUES:
            score += 0.16
        if sentence_tokens & BOUNDARY_CUES:
            score += 0.08
        if statement_numbers & set(re.findall(r"\b\d+(?:\.\d+)?\b", sentence)):
            score += 0.16
        if index not in p_indices:
            score += 0.06
        scores[index] = score
    selected = _mmr_select(rows, scores, min(limit, len(rows)), forced=forced)
    return {
        "kind": "adversarial_probe",
        "indices": list(selected),
        "numbered_text": render_view(rows, selected),
        "pool_size": len(rows),
        "shared_with_p": len(set(selected) & set(p_indices)),
        "mean_relevance": (
            sum(scores[index] for index in selected) / len(selected)
            if selected else 0.0
        ),
    }


def union_view(numbered_ruling, *views):
    rows = parse_numbered_ruling(numbered_ruling)
    selected = sorted({index for view in views for index in view.get("indices", [])})
    return {
        "kind": "public_union",
        "indices": selected,
        "numbered_text": render_view(rows, selected),
        "pool_size": len(rows),
    }


def lexical_coverage(statement, numbered_ruling, evidence):
    rows = dict(parse_numbered_ruling(numbered_ruling))
    claim = {token for token in tokens(statement) if len(token) > 2}
    cited = set(tokens(" ".join(rows.get(index, "") for index in evidence)))
    return len(claim & cited) / len(claim) if claim else 0.0
