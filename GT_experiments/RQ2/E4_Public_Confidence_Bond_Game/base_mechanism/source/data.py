"""Auditable raw-TSV loading and leakage-safe split construction for V13.

The original PolitiHop TSV files are the only data source.  Claim identity is
computed with a deliberately stronger normalisation than earlier experiments:
Unicode NFKC, straightened quotes, case-folding, and whitespace collapse.  The
SHA-256 key of the exact, unmodified statement is retained alongside the
normalised key so every removal can be audited.

Cleaning priority is test > validation > train:

* keep the first public occurrence of a claim within each raw split;
* append every distinct gold evidence chain from its duplicate annotation rows;
* remove every raw test claim from validation;
* remove every raw validation or test claim from training.

Gold annotations are parsed here for *offline* use, but ``public_view`` and the
generation API in :mod:`collect_shared_p` explicitly exclude them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from multiagent import common


SPLITS = ("train", "valid", "test")
_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\uff07": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\uff02": '"',
    }
)
_WS_RE = re.compile(r"\s+")

# Filter explicit verdict sentences from the evidence shown to P, A and J. The
# game and its matched A3 comparison share the same filter.
EVIDENCE_FILTER_VERSION = "v13_explicit_verdict_filter_1"
_RATING_TERM = (
    r"(?:half[- ]true|mostly\s+(?:true|false|correct|incorrect|accurate|inaccurate)"
    r"|barely\s+true|pants\s+on\s+fire|true|false|correct|incorrect|accurate"
    r"|inaccurate|unsupported|misleading)"
)
EXPLICIT_VERDICT_RE = re.compile(
    rf"""
    (?:
        \b(?:we|politifact)\s+(?:rate|rated)\b
      | \bour\s+(?:rating|ruling)\b
      | \b(?:[\w'’.-]+\s+)?(?:claim|statement|post|assertion)\s+
          (?:is|was|seems|appears|rates?)\s+{_RATING_TERM}\b
      | \bwe\s+(?:find|found|conclude|concluded)\b[^.!?]{{0,140}}
          \b(?:claim|statement|post|assertion)\b[^.!?]{{0,40}}
          \b(?:to\s+be|is|was)\s+{_RATING_TERM}\b
      | \bwe\s+(?:find|found|conclude|concluded)\b[^,.!?;]{{0,100}}
          \b(?:is|was|to\s+be|mostly|largely|basically|essentially|broadly|more)\s+
          (?:correct|incorrect|accurate|inaccurate|true|false|misleading)\b
      | \b(?:truth-o-meter|pants\s+on\s+fire)\b
      | \b(?:mostly\s+true|mostly\s+false|half[- ]true|true|false)\s*
          [:\-\u2013\u2014]+\s*(?:the|this)\s+(?:claim|statement|post)\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def is_explicit_verdict_sentence(sentence: Any) -> bool:
    """Return whether a ruling sentence directly states a fact-check verdict."""

    text = str(sentence)
    # A question about whether a claim is accurate is not itself a verdict.
    # Preserve it unless the same sentence also contains an explicit rating.
    inquiry = re.search(
        r"\b(?:wonder(?:ed|ing)?|want(?:ed)?\s+to\s+(?:see|know)|"
        r"evaluate|determine)\b[^.!?]{0,80}\b(?:if|whether)\b",
        text,
        re.IGNORECASE,
    )
    explicit_rating = re.search(
        r"\b(?:we|politifact)\s+(?:rate|rated)\b|"
        r"\bour\s+(?:rating|ruling)\b|\btruth-o-meter\b",
        text,
        re.IGNORECASE,
    )
    inquiry_resolution = re.search(
        r"\b(?:and|but)\s+(?:it|that|he|she|they)\s+"
        r"(?:is|was|are|were)(?:\s+indeed)?(?:\s+(?:true|false|correct|incorrect))?\b",
        text,
        re.IGNORECASE,
    )
    if inquiry and inquiry_resolution:
        return True
    if inquiry and not explicit_rating and not inquiry_resolution:
        return bool(common.VERDICT_RE.search(text))
    return bool(common.VERDICT_RE.search(text) or EXPLICIT_VERDICT_RE.search(text))


def build_nonleaking_numbered_ruling(raw: Any) -> tuple[str, list[int], list[int]]:
    """Build the visible pool while preserving original sentence indices.

    Returns ``(numbered_text, visible_indices, filtered_verdict_indices)``.
    The 600-word behaviour intentionally matches ``multiagent.common`` so the
    only data-policy difference is the stronger anti-leakage predicate.
    """

    kept: list[tuple[int, str]] = []
    filtered: list[int] = []
    word_budget = int(common.MAX_RULING_WORDS)
    for index, sentence in enumerate(common.parse_ruling_sentences(raw)):
        if is_explicit_verdict_sentence(sentence):
            filtered.append(index)
            continue
        n_words = len(str(sentence).split())
        if word_budget - n_words < 0 and kept:
            break
        word_budget -= n_words
        kept.append((index, str(sentence)))
    return (
        "\n".join(f"[{index}] {sentence}" for index, sentence in kept),
        [index for index, _ in kept],
        filtered,
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: Any) -> str:
    return sha256_bytes(str(value).encode("utf-8"))


def file_sha256(path: str | Path) -> str:
    """Hash one source file without loading it all into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalise_claim_text(statement: Any) -> str:
    """Canonicalise claim text for duplicate/leakage detection.

    Quote straightening is performed both before and after NFKC so full-width
    and typographic forms converge to the same key.  ``casefold`` is used rather
    than ``lower`` because it is the Unicode-aware operation intended for
    caseless matching.
    """

    text = str(statement).translate(_QUOTE_TRANSLATION)
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_TRANSLATION)
    return _WS_RE.sub(" ", text.casefold()).strip()


normalize_claim_text = normalise_claim_text


def claim_key(statement: Any) -> str:
    """SHA-256 key of the canonical claim text."""

    return sha256_text(normalise_claim_text(statement))


def exact_claim_key(statement: Any) -> str:
    """SHA-256 key of the exact source statement, before any normalisation."""

    return sha256_text(str(statement))


def default_split_paths(root: str | Path | None = None) -> dict[str, Path]:
    if root is None:
        root = Path(__file__).resolve().parent.parent
    data_dir = Path(root) / "data"
    return {split: data_dir / f"politihop_{split}.tsv" for split in SPLITS}


def _canonical_row_hash(row: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {str(key): str(value) for key, value in row.items()},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_text(payload)


def _target_from_tsv(row: Mapping[str, Any]) -> dict[str, Any]:
    label_name = str(row.get("annotated_label", "")).strip().casefold()
    if label_name not in common.ANNOTATED_LABEL_MAP:
        raise ValueError(f"Unknown annotated_label {row.get('annotated_label')!r}")
    return {
        "true_label": int(common.ANNOTATED_LABEL_MAP[label_name]),
        "gold_evidence_sets": [
            sorted(int(value) for value in evidence_set)
            for evidence_set in common.parse_gold_evidence(
                row.get("annotated_evidence", "")
            )
        ],
    }


def load_raw_split(path: str | Path, split: str) -> list[dict[str, Any]]:
    """Load every valid labelled source row without deduplication.

    ``offline_targets`` remains nested so public generation records can be
    constructed by dropping one explicit field instead of maintaining a
    fragile blacklist of individual gold names.
    """

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    source = Path(path)
    source_digest = file_sha256(source)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"statement", "ruling", "annotated_label"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{source} is missing TSV columns {sorted(missing)}")
        for source_row_index, raw in enumerate(reader):
            statement = str(raw.get("statement", ""))
            if not statement.strip():
                continue
            try:
                target = _target_from_tsv(raw)
            except ValueError:
                # Match the original baseline's policy of ignoring rows whose
                # label is outside the legal three-class task.
                continue
            numbered, visible, filtered_verdicts = build_nonleaking_numbered_ruling(
                raw.get("ruling", "")
            )
            rows.append(
                {
                    "split": split,
                    "source_row_index": int(source_row_index),
                    "article_id": str(raw.get("article_id", "")),
                    "statement": statement,
                    "normalised_statement": normalise_claim_text(statement),
                    "claim_key": claim_key(statement),
                    "exact_claim_key": exact_claim_key(statement),
                    "numbered_ruling": numbered,
                    "visible_evidence_indices": [int(value) for value in visible],
                    "filtered_verdict_sentence_indices": [
                        int(value) for value in filtered_verdicts
                    ],
                    "evidence_filter_version": EVIDENCE_FILTER_VERSION,
                    "offline_targets": target,
                    "source_path": str(source.resolve()),
                    "source_file_sha256": source_digest,
                    "source_row_sha256": _canonical_row_hash(raw),
                }
            )
    return rows


def _deduplicate_merge_targets(
    rows: Iterable[Mapping[str, Any]], excluded_keys: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """Keep one public claim row while preserving all alternative gold chains.

    Duplicate PolitiHop rows use the same claim, ruling and label but can encode
    different valid evidence chains.  Sentence indices from different chains
    remain separate reference sets; they are never unioned into an artificial
    chain.  The first row supplies the public input and stable provenance.
    """

    excluded = set(str(value) for value in excluded_keys)
    grouped: dict[str, dict[str, Any]] = {}
    for source_row in rows:
        row = dict(source_row)
        key = str(row["claim_key"])
        if key in excluded:
            continue
        target = offline_targets(row)
        chains = [sorted(set(map(int, chain))) for chain in target["gold_evidence_sets"]]
        if key not in grouped:
            row["offline_targets"] = {
                "true_label": int(target["true_label"]),
                "gold_evidence_sets": [],
            }
            row["merged_source_row_indices"] = []
            row["merged_source_row_sha256s"] = []
            grouped[key] = row
        retained = grouped[key]
        retained_target = retained["offline_targets"]
        if int(retained_target["true_label"]) != int(target["true_label"]):
            raise ValueError(f"Conflicting labels for duplicate claim {key}")
        if str(retained["numbered_ruling"]) != str(row["numbered_ruling"]):
            raise ValueError(
                f"Duplicate claim {key} has different public evidence pools; "
                "evidence indices cannot be merged safely"
            )
        existing = {
            tuple(map(int, chain))
            for chain in retained_target["gold_evidence_sets"]
        }
        for chain in chains:
            chain_key = tuple(chain)
            if chain_key not in existing:
                retained_target["gold_evidence_sets"].append(chain)
                existing.add(chain_key)
        retained["merged_source_row_indices"].append(int(row["source_row_index"]))
        retained["merged_source_row_sha256s"].append(str(row["source_row_sha256"]))
    clean = list(grouped.values())
    for clean_index, row in enumerate(clean):
        row["clean_index"] = int(clean_index)
    return clean


def public_view(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return only fields that may enter a generation function."""

    return {
        "split": str(row["split"]),
        # ``index`` is the stable post-cleaning experiment index consumed by
        # downstream sharding/seeding code; source_row_index remains available
        # for tracing back to the unmodified TSV.
        "index": int(row["clean_index"]),
        "clean_index": int(row["clean_index"]),
        "source_row_index": int(row["source_row_index"]),
        "article_id": str(row.get("article_id", "")),
        "statement": str(row["statement"]),
        "claim_key": str(row["claim_key"]),
        "exact_claim_key": str(row["exact_claim_key"]),
        "numbered_ruling": str(row["numbered_ruling"]),
        "visible_evidence_indices": [
            int(value) for value in row["visible_evidence_indices"]
        ],
        "filtered_verdict_sentence_indices": [
            int(value) for value in row.get("filtered_verdict_sentence_indices", [])
        ],
        "evidence_filter_version": str(row.get("evidence_filter_version", "")),
        "source_path": str(row["source_path"]),
        "source_file_sha256": str(row["source_file_sha256"]),
        "source_row_sha256": str(row["source_row_sha256"]),
    }


def offline_targets(row: Mapping[str, Any]) -> dict[str, Any]:
    target = row.get("offline_targets")
    if not isinstance(target, Mapping):
        raise ValueError("row has no separately stored offline_targets")
    return {
        "true_label": int(target["true_label"]),
        "gold_evidence_sets": [
            [int(value) for value in values]
            for values in target["gold_evidence_sets"]
        ],
    }


def _duplicate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["claim_key"] for row in rows)
    duplicate_keys = sorted(key for key, count in counts.items() if count > 1)
    return {
        "raw_rows": len(rows),
        "unique_normalised_claims": len(counts),
        "within_split_duplicate_rows": len(rows) - len(counts),
        "within_split_duplicate_keys": len(duplicate_keys),
        "duplicate_claim_keys": duplicate_keys,
    }


def prepare_clean_splits(
    split_paths: Mapping[str, str | Path] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load, audit, and clean all three splits in one deterministic operation."""

    paths = default_split_paths() if split_paths is None else {
        split: Path(split_paths[split]) for split in SPLITS
    }
    raw = {split: load_raw_split(paths[split], split) for split in SPLITS}
    keys = {
        split: {row["claim_key"] for row in raw[split]} for split in SPLITS
    }
    cross_sets = {
        "train_valid": keys["train"] & keys["valid"],
        "train_test": keys["train"] & keys["test"],
        "valid_test": keys["valid"] & keys["test"],
    }

    clean_test = _deduplicate_merge_targets(raw["test"])
    clean_valid = _deduplicate_merge_targets(raw["valid"], keys["test"])
    clean_train = _deduplicate_merge_targets(
        raw["train"], keys["valid"] | keys["test"]
    )
    clean = {"train": clean_train, "valid": clean_valid, "test": clean_test}

    report: dict[str, Any] = {
        "normalisation": "NFKC+straight_quotes+casefold+collapsed_whitespace",
        "cleaning_priority": "test>valid>train",
        "sources": {
            split: {
                "path": str(paths[split].resolve()),
                "sha256": file_sha256(paths[split]),
            }
            for split in SPLITS
        },
        "splits": {},
        "cross_split_overlap": {
            name: {
                "claims": len(overlap),
                "claim_keys": sorted(overlap),
            }
            for name, overlap in cross_sets.items()
        },
    }
    for split in SPLITS:
        summary = _duplicate_summary(raw[split])
        summary["clean_rows"] = len(clean[split])
        summary["clean_rows_with_filtered_verdicts"] = sum(
            bool(row.get("filtered_verdict_sentence_indices"))
            for row in clean[split]
        )
        summary["filtered_verdict_sentences_in_clean_rows"] = sum(
            len(row.get("filtered_verdict_sentence_indices", ()))
            for row in clean[split]
        )
        summary["cross_split_rows_excluded"] = (
            summary["unique_normalised_claims"] - len(clean[split])
        )
        summary["retained_gold_evidence_sets"] = sum(
            len(offline_targets(row)["gold_evidence_sets"])
            for row in clean[split]
        )
        summary["source_rows_merged_into_clean_claims"] = sum(
            max(0, len(row.get("merged_source_row_indices", ())) - 1)
            for row in clean[split]
        )
        report["splits"][split] = summary

    clean_keys = {
        split: {row["claim_key"] for row in clean[split]} for split in SPLITS
    }
    report["clean_cross_split_overlap"] = {
        "train_valid": len(clean_keys["train"] & clean_keys["valid"]),
        "train_test": len(clean_keys["train"] & clean_keys["test"]),
        "valid_test": len(clean_keys["valid"] & clean_keys["test"]),
    }
    return clean, report


def data_audit(
    split_paths: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Convenience API returning only the serialisable audit report."""

    return prepare_clean_splits(split_paths)[1]


__all__ = [
    "EVIDENCE_FILTER_VERSION",
    "EXPLICIT_VERDICT_RE",
    "SPLITS",
    "build_nonleaking_numbered_ruling",
    "claim_key",
    "data_audit",
    "default_split_paths",
    "exact_claim_key",
    "file_sha256",
    "load_raw_split",
    "normalise_claim_text",
    "normalize_claim_text",
    "offline_targets",
    "is_explicit_verdict_sentence",
    "prepare_clean_splits",
    "public_view",
    "sha256_text",
]
