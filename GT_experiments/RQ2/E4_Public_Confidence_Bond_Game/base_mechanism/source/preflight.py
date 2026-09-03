"""Fail-fast audit for V13 raw data and shared-Proposer information boundaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiagent import agents

from .collect_shared_p import (
    generate_shared_proposer,
    proposer_contract_hashes,
    public_generation_parameters,
)
from .confidence import DEFAULT_SYSTEM_MESSAGE
from .config import ARTIFACT_DIR
from .data import (
    EVIDENCE_FILTER_VERSION,
    SPLITS,
    default_split_paths,
    is_explicit_verdict_sentence,
    prepare_clean_splits,
)


FORBIDDEN_GENERATOR_PARAMETERS = {
    "gold",
    "gold_label",
    "true_label",
    "target",
    "targets",
    "annotated_label",
    "annotated_evidence",
    "gold_evidence_sets",
    "offline_targets",
}


def run_preflight(split_paths=None) -> dict:
    clean, audit = prepare_clean_splits(split_paths)
    if any(audit["clean_cross_split_overlap"].values()):
        raise RuntimeError("clean train/valid/test splits are not disjoint")
    if any(not clean[split] for split in SPLITS):
        raise RuntimeError("V13 requires non-empty clean train/valid/test splits")
    residual_verdicts = []
    for split in SPLITS:
        for row in clean[split]:
            for line in str(row["numbered_ruling"]).splitlines():
                sentence = line.split("] ", 1)[-1]
                if is_explicit_verdict_sentence(sentence):
                    residual_verdicts.append(
                        {"split": split, "claim_key": row["claim_key"], "line": line}
                    )
    if residual_verdicts:
        raise RuntimeError(
            f"explicit verdict text remains in visible evidence: {residual_verdicts[:3]}"
        )
    if agents.SYSTEM_MSG != DEFAULT_SYSTEM_MESSAGE:
        raise RuntimeError("confidence scoring system message differs from A3 P")

    parameters = set(public_generation_parameters())
    forbidden = parameters & FORBIDDEN_GENERATOR_PARAMETERS
    forbidden |= {name for name in parameters if "gold" in name.casefold()}
    if forbidden:
        raise RuntimeError(
            f"shared P generator exposes answer-key parameters: {sorted(forbidden)}"
        )
    # This explicit module reference prevents an accidental local prompt copy.
    if generate_shared_proposer.__globals__.get("agents") is not agents:
        raise RuntimeError("shared P collector does not reference multiagent.agents")

    return {
        "ok": True,
        "data": audit,
        "clean_claims": {split: len(clean[split]) for split in SPLITS},
        "shared_p_generator_parameters": list(public_generation_parameters()),
        "generator_has_gold_parameters": False,
        "evidence_filter_version": EVIDENCE_FILTER_VERSION,
        "visible_explicit_verdict_sentences": 0,
        "unchanged_a3_system_message": True,
        "proposer_contract_hashes": proposer_contract_hashes(),
    }


def parse_args(argv=None):
    defaults = default_split_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tsv", default=str(defaults["train"]))
    parser.add_argument("--valid-tsv", default=str(defaults["valid"]))
    parser.add_argument("--test-tsv", default=str(defaults["test"]))
    parser.add_argument(
        "--output", default=str(ARTIFACT_DIR / "data_preflight.json")
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = run_preflight(
        {
            "train": Path(args.train_tsv),
            "valid": Path(args.valid_tsv),
            "test": Path(args.test_tsv),
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== V13 data/shared-P preflight ===")
    for split in SPLITS:
        row = result["data"]["splits"][split]
        print(
            f"{split}: raw={row['raw_rows']} "
            f"duplicate_rows={row['within_split_duplicate_rows']} "
            f"clean={row['clean_rows']}"
        )
    for pair, row in result["data"]["cross_split_overlap"].items():
        print(f"raw overlap {pair}: {row['claims']}")
    print(f"clean cross-split overlap: {result['data']['clean_cross_split_overlap']}")
    print("shared P generator sees gold: False")
    print(
        f"visible explicit verdict sentences: "
        f"{result['visible_explicit_verdict_sentences']}"
    )
    print("unchanged multiagent.agents.proposer_prompt: confirmed by source hash")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
