"""Build a deterministic binary FEVER evidence-selection sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

from FEVER_in_domain_framework import SCHEMA_VERSION
from .io_utils import load_jsonl, write_json, write_jsonl


LABELS = {"SUPPORTS": 0, "REFUTES": 1}


def stable_key(*values):
    text = "|".join(str(value) for value in values)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_page_id(value):
    """Match canonically equivalent Unicode spellings of a FEVER page ID."""
    return unicodedata.normalize("NFC", str(value))


def evidence_chains(row):
    chains = []
    seen = set()
    for raw_chain in row.get("evidence", []):
        chain = []
        for item in raw_chain:
            if len(item) < 4 or item[2] is None or item[3] is None:
                continue
            reference = (str(item[2]), int(item[3]))
            if reference not in chain:
                chain.append(reference)
        key = tuple(chain)
        if key and key not in seen:
            chains.append(chain)
            seen.add(key)
    return chains


def select_claims(rows, sample_size, seed):
    if sample_size < 2 or sample_size % 2:
        raise ValueError("sample-size must be a positive even number")
    per_label = sample_size // 2
    selected = []
    for label in LABELS:
        candidates = [
            row for row in rows
            if row.get("label") == label and evidence_chains(row)
        ]
        candidates.sort(key=lambda row: stable_key(seed, row["id"]))
        if len(candidates) < per_label:
            raise RuntimeError(f"Only {len(candidates)} usable {label} claims")
        selected.extend(candidates[:per_label])
    selected.sort(key=lambda row: stable_key(seed, "final", row["id"]))
    return selected


def parse_wiki_lines(raw):
    sentences = {}
    for line in str(raw).splitlines():
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        try:
            sentence_id = int(fields[0])
        except ValueError:
            continue
        text = fields[1].strip()
        if text:
            sentences[sentence_id] = text
    return sentences


def load_pages(wiki_dir, page_ids):
    requested = {
        canonical_page_id(page_id): str(page_id) for page_id in page_ids
    }
    remaining = set(requested)
    pages = {}
    files = sorted(
        path for path in Path(wiki_dir).rglob("*.jsonl")
        if path.name.startswith("._") is False
        and "__MACOSX" not in path.parts
    )
    if not files:
        raise FileNotFoundError(f"No Wikipedia JSONL files found under {wiki_dir}")
    for position, path in enumerate(files, 1):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                page_id = canonical_page_id(row.get("id", ""))
                if page_id in remaining:
                    pages[requested[page_id]] = parse_wiki_lines(row.get("lines", ""))
                    remaining.remove(page_id)
        if position % 20 == 0 or not remaining:
            print(
                f"wiki_files={position}/{len(files)} pages_found={len(pages)} "
                f"remaining={len(remaining)}",
                flush=True,
            )
        if not remaining:
            break
    if remaining:
        preview = ", ".join(requested[value] for value in sorted(remaining)[:10])
        raise RuntimeError(f"Missing {len(remaining)} FEVER pages: {preview}")
    return pages


def build_record(row, pages, pool_size, seed):
    chains = evidence_chains(row)
    gold_refs = {reference for chain in chains for reference in chain}
    missing = [
        reference for reference in gold_refs
        if reference[1] not in pages.get(reference[0], {})
    ]
    if missing:
        return None, {"reason": "missing_gold_sentence", "references": missing}

    page_ids = sorted({page_id for page_id, _ in gold_refs})
    candidates = []
    for page_id in page_ids:
        for sentence_id, text in pages[page_id].items():
            candidates.append((page_id, sentence_id, text))

    gold_units = [
        (page_id, sentence_id, pages[page_id][sentence_id])
        for page_id, sentence_id in sorted(gold_refs)
    ]
    distractors = [
        unit for unit in candidates if (unit[0], unit[1]) not in gold_refs
    ]
    distractors.sort(
        key=lambda unit: stable_key(seed, row["id"], unit[0], unit[1])
    )
    capacity = max(0, pool_size - len(gold_units))
    pool = gold_units + distractors[:capacity]
    pool.sort(key=lambda unit: stable_key(seed, "board", row["id"], unit[0], unit[1]))

    local_index = {
        (page_id, sentence_id): index
        for index, (page_id, sentence_id, _) in enumerate(pool)
    }
    local_chains = [
        [local_index[reference] for reference in chain]
        for chain in chains
        if all(reference in local_index for reference in chain)
    ]
    local_chains = sorted({tuple(sorted(chain)) for chain in local_chains})
    evidence_units = [
        {
            "index": index,
            "page_id": page_id,
            "sentence_id": sentence_id,
            "text": text,
        }
        for index, (page_id, sentence_id, text) in enumerate(pool)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "fever_id": int(row["id"]),
        "claim": str(row["claim"]),
        "true_label": LABELS[row["label"]],
        "label_text": row["label"],
        "gold_evidence_sets": [list(chain) for chain in local_chains],
        "visible_evidence_indices": list(range(len(pool))),
        "numbered_evidence": "\n".join(
            f"[{unit['index']}] {unit['text']}" for unit in evidence_units
        ),
        "evidence_units": evidence_units,
        "source_pages": page_ids,
    }, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--claims", default="FEVER_in_domain_framework/data/paper_dev.jsonl"
    )
    parser.add_argument(
        "--wiki-dir", default="FEVER_in_domain_framework/data/wiki-pages"
    )
    parser.add_argument(
        "--output", default="FEVER_in_domain_framework/data/fever_binary_100.jsonl"
    )
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--pool-size", type=int, default=30)
    parser.add_argument("--seed", default="fever-external-v1")
    args = parser.parse_args()

    raw = load_jsonl(args.claims)
    selected = select_claims(raw, args.sample_size, args.seed)
    page_ids = {
        page_id
        for row in selected
        for chain in evidence_chains(row)
        for page_id, _ in chain
    }
    pages = load_pages(args.wiki_dir, page_ids)
    prepared, excluded = [], []
    for row in selected:
        record, reason = build_record(row, pages, args.pool_size, args.seed)
        if record is None:
            excluded.append({"fever_id": row["id"], **reason})
        else:
            prepared.append(record)
    if excluded:
        raise RuntimeError(
            f"The preselected sample has {len(excluded)} missing evidence rows; "
            "the official claim file and Wikipedia snapshot may not match"
        )
    if len(prepared) != args.sample_size:
        raise RuntimeError(f"Prepared {len(prepared)} of {args.sample_size} claims")

    output = Path(args.output)
    write_jsonl(output, prepared)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_claim_file": str(Path(args.claims)),
        "source_wikipedia_snapshot": "FEVER June 2017 pre-processed pages",
        "sample_seed": args.seed,
        "sample_size": len(prepared),
        "label_counts": dict(Counter(row["label_text"] for row in prepared)),
        "excluded_label": "NOT ENOUGH INFO",
        "evidence_pool_construction": "all gold sentences plus deterministic same-page distractors",
        "page_retrieval_condition": "gold evidence pages supplied",
        "pool_size_requested": args.pool_size,
        "pool_size_min": min(len(row["evidence_units"]) for row in prepared),
        "pool_size_max": max(len(row["evidence_units"]) for row in prepared),
        "claims_with_multiple_gold_chains": sum(
            len(row["gold_evidence_sets"]) > 1 for row in prepared
        ),
        "gold_labels_not_visible_to_models": True,
        "gold_sentence_markers_not_visible_to_models": True,
        "policy_tuning_on_fever": False,
    }
    write_json(output.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
