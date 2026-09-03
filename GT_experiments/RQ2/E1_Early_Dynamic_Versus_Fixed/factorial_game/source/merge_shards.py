"""Merge V5 rollout shards and enforce complete 4x4 coverage per claim."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .collect_full import full_pairs
from .runtime import append_jsonl, load_jsonl, stable_json, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-claims", type=int, required=True)
    return parser.parse_args()


def validate(records, expected_claims):
    by_id = {}
    by_claim = defaultdict(set)
    blind_by_claim = {}
    for record in records:
        rollout_id = record["rollout_id"]
        if rollout_id in by_id:
            if stable_json(by_id[rollout_id]) != stable_json(record):
                raise ValueError(f"Conflicting duplicate: {rollout_id}")
            continue
        by_id[rollout_id] = record
        index = int(record["index"])
        by_claim[index].add((record["p_strategy"], record["a_strategy"]))
        blind = stable_json(record["blind_judge"])
        if index in blind_by_claim and blind_by_claim[index] != blind:
            raise ValueError(f"Blind verdict changed within claim {index}")
        blind_by_claim[index] = blind
    expected_pairs = set(full_pairs())
    expected_indices = set(range(expected_claims))
    if set(by_claim) != expected_indices:
        missing = sorted(expected_indices - set(by_claim))
        extra = sorted(set(by_claim) - expected_indices)
        raise ValueError(f"Claim coverage mismatch missing={missing} extra={extra}")
    incomplete = {
        index: sorted(expected_pairs - pairs)
        for index, pairs in by_claim.items()
        if pairs != expected_pairs
    }
    if incomplete:
        preview = dict(list(sorted(incomplete.items()))[:5])
        raise ValueError(f"Incomplete 4x4 claims: {preview}")
    ordered = sorted(
        by_id.values(),
        key=lambda row: (
            int(row["index"]),
            row["p_strategy"],
            row["a_strategy"],
        ),
    )
    return ordered


def main():
    args = parse_args()
    records = []
    for pattern in args.inputs:
        matches = sorted(Path().glob(pattern))
        if not matches and Path(pattern).exists():
            matches = [Path(pattern)]
        if not matches:
            raise FileNotFoundError(pattern)
        for path in matches:
            records.extend(load_jsonl(path))
    ordered = validate(records, args.expected_claims)
    output = Path(args.output)
    if output.exists():
        output.unlink()
    for record in ordered:
        append_jsonl(output, record)
    pair_counts = Counter(
        (row["p_strategy"], row["a_strategy"]) for row in ordered
    )
    write_json(
        output.with_suffix(".manifest.json"),
        {
            "claims": args.expected_claims,
            "rollouts": len(ordered),
            "expected_rollouts": args.expected_claims * 16,
            "all_claims_complete": True,
            "pair_counts": {
                f"{p}|{a}": count
                for (p, a), count in sorted(pair_counts.items())
            },
        },
    )
    print(f"Merged {len(ordered)} rollouts into {output}")


if __name__ == "__main__":
    main()
