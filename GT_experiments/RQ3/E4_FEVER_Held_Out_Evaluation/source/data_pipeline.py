"""Download and prepare disjoint FEVER train, paper-dev and paper-test samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .download_fever import BASE, download
from .io_utils import load_jsonl, write_json, write_jsonl
from .prepare_sample import (
    build_record, evidence_chains, load_pages, select_claims,
)
from FEVER_in_domain_framework import SCHEMA_VERSION
from .config import DATA_DIR, POOL_SIZE, SOURCE_SIZES, SPLIT_FILES, SPLIT_SIZES


def claim_key(text):
    normalised = re.sub(r"\s+", " ", str(text).strip().casefold())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def convert(record, split, index):
    return {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "index": index,
        "clean_index": index,
        "article_id": str(record["fever_id"]),
        "statement": record["claim"],
        "claim_key": claim_key(record["claim"]),
        "numbered_ruling": record["numbered_evidence"],
        "visible_evidence_indices": record["visible_evidence_indices"],
        "evidence_units": record["evidence_units"],
        "offline_targets": {
            "true_label": int(record["true_label"]),
            "label_text": record["label_text"],
            "gold_evidence_sets": record["gold_evidence_sets"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wiki-dir", default="FEVER_in_domain_framework/data/wiki-pages"
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    selected = {}
    for split, filename in SPLIT_FILES.items():
        path = data_dir / filename
        download(f"{BASE}/{filename}", path, SOURCE_SIZES[filename])
        selected[split] = select_claims(
            load_jsonl(path), SPLIT_SIZES[split], f"fever-paj-v1:{split}"
        )
    all_pages = {
        page_id
        for rows in selected.values() for row in rows
        for chain in evidence_chains(row) for page_id, _ in chain
    }
    pages = load_pages(args.wiki_dir, all_pages)

    manifests = {}
    split_keys = {}
    for split, rows in selected.items():
        prepared = []
        for index, row in enumerate(rows):
            record, error = build_record(
                row, pages, POOL_SIZE, f"fever-paj-v1:{split}"
            )
            if error:
                raise RuntimeError(f"FEVER {row['id']} preparation failed: {error}")
            prepared.append(convert(record, split, index))
        output = data_dir / f"{split}.jsonl"
        write_jsonl(output, prepared)
        split_keys[split] = {row["claim_key"] for row in prepared}
        manifests[split] = {
            "source": SPLIT_FILES[split],
            "claims": len(prepared),
            "labels": dict(Counter(
                row["offline_targets"]["label_text"] for row in prepared
            )),
            "multiple_evidence_chain_claims": sum(
                len(row["offline_targets"]["gold_evidence_sets"]) > 1
                for row in prepared
            ),
            "sample_seed": f"fever-paj-v1:{split}",
        }
    overlaps = {
        "train_valid": len(split_keys["train"] & split_keys["valid"]),
        "train_test": len(split_keys["train"] & split_keys["test"]),
        "valid_test": len(split_keys["valid"] & split_keys["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Cross-split claim overlap: {overlaps}")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "task": "binary FEVER SUPPORTS versus REFUTES",
        "splits": manifests,
        "cross_split_exact_normalised_overlap": overlaps,
        "pool_size": POOL_SIZE,
        "page_condition": "annotated evidence pages with same-page distractors",
        "test_generation_submitted_separately": True,
    }
    write_json(data_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
