"""Merge V13 shared-P, game, or matched-A3 shards with strict completeness checks."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json

from .config import BONDS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("shared-p", "game", "matched-a3"), required=True)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def merge(kind, split, num_shards, input_dir, output):
    input_dir, output = Path(input_dir), Path(output)
    paths = [
        input_dir / f"{split}_shard{index:02d}-of-{num_shards:02d}.jsonl"
        for index in range(num_shards)
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing shards: {missing}")
    rows = [row for path in paths for row in load_jsonl(path)]
    identity_field = "rollout_id" if kind != "shared-p" else "claim_key"
    identities = [str(row[identity_field]) for row in rows]
    if len(identities) != len(set(identities)):
        raise RuntimeError(f"Duplicate {identity_field} values in {kind}")
    claim_counts = Counter(str(row["claim_key"]) for row in rows)
    expected_per_claim = len(BONDS) if kind == "game" else 1
    invalid = {key: value for key, value in claim_counts.items() if value != expected_per_claim}
    if invalid:
        raise RuntimeError(f"Incomplete {kind} claim cells: {list(invalid.items())[:5]}")
    if kind == "game":
        cells = Counter((str(row["claim_key"]), str(row.get("bond"))) for row in rows)
        if any(value != 1 for value in cells.values()):
            raise RuntimeError("Duplicate game claim/bond cells")
        for key in claim_counts:
            observed = {bond for claim, bond in cells if claim == key}
            if observed != set(BONDS):
                raise RuntimeError(f"Claim {key} has bonds {sorted(observed)}")
    def report_hash(row):
        return str(
            row.get("p_report_hash")
            or (row.get("hashes") or {}).get("p_report_sha256")
            or ""
        )

    p_hashes = {}
    for row in rows:
        key, current_hash = str(row["claim_key"]), report_hash(row)
        if not current_hash:
            raise RuntimeError(f"Missing p_report_hash for {key}")
        prior = p_hashes.setdefault(key, current_hash)
        if prior != current_hash:
            raise RuntimeError(f"P report changed across cells for {key}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    order = {bond: index for index, bond in enumerate(BONDS)}
    rows.sort(key=lambda row: (str(row["claim_key"]), order.get(row.get("bond"), 0)))
    for row in rows:
        append_jsonl(output, row)
    manifest = {
        "kind": kind,
        "split": split,
        "claims": len(claim_counts),
        "rows": len(rows),
        "expected_rows": len(claim_counts) * expected_per_claim,
        "complete": len(rows) == len(claim_counts) * expected_per_claim,
        "unique_p_reports": len(set(p_hashes.values())),
        "source_shards": [str(path) for path in paths],
    }
    write_json(output.with_suffix(".manifest.json"), manifest)
    return manifest


def main():
    args = parse_args()
    summary = merge(
        args.kind, args.split, args.num_shards, args.input_dir, args.output
    )
    print(summary)


if __name__ == "__main__":
    main()
