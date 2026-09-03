"""Fail-fast audit before any expensive V15 GPU job is submitted."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from game_theory_experiments_v13_bonded_paj.data import prepare_clean_splits

from . import SCHEMA_VERSION
from .config import A_ACTIONS, PAYOFFS, P_ACTIONS
from .io_utils import write_json
from .prompts import adversary_prompt, proposer_prompt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="game_theory_experiments_v15_final_dynamic_paj/artifacts/preflight.json",
    )
    return parser.parse_args()


def audit() -> dict:
    clean, data_report = prepare_clean_splits()
    keys = {split: {str(row["claim_key"]) for row in rows} for split, rows in clean.items()}
    overlaps = {
        "train_valid": len(keys["train"] & keys["valid"]),
        "train_test": len(keys["train"] & keys["test"]),
        "valid_test": len(keys["valid"] & keys["test"]),
    }
    empty_pools = {
        split: sum(not str(row.get("numbered_ruling", "")).strip() for row in rows)
        for split, rows in clean.items()
    }
    generation_parameters = {
        "proposer_prompt": sorted(inspect.signature(proposer_prompt).parameters),
        "adversary_prompt": sorted(inspect.signature(adversary_prompt).parameters),
    }
    forbidden = {"gold", "true_label", "gold_label", "gold_evidence", "offline_targets"}
    prompt_parameter_leak = {
        name: sorted(set(parameters) & forbidden)
        for name, parameters in generation_parameters.items()
    }
    p_prompts_distinct = (
        proposer_prompt(P_ACTIONS[0], "claim", "[0] evidence")
        != proposer_prompt(P_ACTIONS[1], "claim", "[0] evidence")
    )
    checks = {
        "all_clean_splits_nonempty": all(clean.values()),
        "no_clean_cross_split_overlap": not any(overlaps.values()),
        "no_empty_evidence_pool": not any(empty_pools.values()),
        "no_gold_prompt_parameters": not any(prompt_parameter_leak.values()),
        "two_distinct_p_actions": len(P_ACTIONS) == 2 and p_prompts_distinct,
        "accept_plus_two_distinct_a_challenges": tuple(A_ACTIONS)
        == ("A-ACCEPT", "A-LABEL-CHALLENGE", "A-EVIDENCE-CHALLENGE"),
        "payoff_is_explicit_linear_weight_vector": len(PAYOFFS.to_dict()) > 0,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "ready_to_submit": all(checks.values()),
        "checks": checks,
        "clean_split_sizes": {split: len(rows) for split, rows in clean.items()},
        "clean_overlap": overlaps,
        "empty_evidence_pools": empty_pools,
        "generation_prompt_parameters": generation_parameters,
        "prompt_parameter_leak": prompt_parameter_leak,
        "actions": {"P": list(P_ACTIONS), "A": list(A_ACTIONS)},
        "frozen_linear_payoff_weights": PAYOFFS.to_dict(),
        "data_audit": data_report,
    }


def main():
    args = parse_args()
    result = audit()
    write_json(Path(args.output), result)
    print(json.dumps({key: result[key] for key in ("ready_to_submit", "checks", "clean_split_sizes")}, indent=2))
    if not result["ready_to_submit"]:
        raise SystemExit("V15 preflight failed; no GPU job should be submitted")


if __name__ == "__main__":
    main()
