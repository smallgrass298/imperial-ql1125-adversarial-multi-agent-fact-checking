"""Refresh cached V15 gold targets without regenerating any LLM report.

The public claim, P/A/J reports and decisions are copied unchanged.  Only the
offline ``gold_evidence_sets`` block is replaced with the repaired collection
of alternative reference chains produced by ``prepare_clean_splits``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

from game_theory_experiments_v13_bonded_paj.data import (
    claim_key,
    offline_targets,
    prepare_clean_splits,
)


def rematerialize_rows(
    rows: Iterable[Mapping], target_by_key: Mapping[str, Mapping]
) -> tuple[list[dict], int]:
    refreshed: list[dict] = []
    changed = 0
    for source in rows:
        row = dict(source)
        key = str(row.get("claim_key") or claim_key(row.get("statement", "")))
        if key not in target_by_key:
            raise KeyError(f"Cached row has no clean target for claim_key={key}")
        target = target_by_key[key]
        replacement = {
            "true_label": int(target["true_label"]),
            "gold_evidence_sets": [
                [int(value) for value in chain]
                for chain in target["gold_evidence_sets"]
            ],
        }
        if row.get("offline_targets") != replacement:
            changed += 1
        row["offline_targets"] = replacement
        refreshed.append(row)
    return refreshed, changed


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("--output must differ from --input so the archived file is preserved")

    clean, audit = prepare_clean_splits()
    target_by_key = {
        str(row["claim_key"]): offline_targets(row)
        for row in clean[args.split]
    }
    rows, changed = rematerialize_rows(load_jsonl(args.input), target_by_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "split": args.split,
        "rows": len(rows),
        "rows_with_changed_offline_targets": changed,
        "clean_claims": len(clean[args.split]),
        "retained_gold_evidence_sets": audit["splits"][args.split][
            "retained_gold_evidence_sets"
        ],
        "llm_reports_regenerated": False,
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
