from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict

from .io_utils import load_jsonl, write_json
from .payoff import materialise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True)
    parser.add_argument("--diverse-view", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _audit(rows):
    materialised = [row if row.get("phase") == "offline_materialised" else materialise(row) for row in rows]
    by_action = defaultdict(list)
    for row in materialised:
        by_action[row["a_action"]].append(row)
    actions = {}
    for action, values in sorted(by_action.items()):
        events = [row["outcome"]["public"]["events"] for row in values]
        actions[action] = {
            "cells": len(values),
            "direct_candidate_benefit_rate": sum(event["direct_candidate_benefit"] for event in events) / len(events),
            "direct_candidate_harm_rate": sum(event["direct_candidate_harm"] for event in events) / len(events),
            "judge_retained_benefit_rate": sum(event["realised_benefit"] for event in events) / len(events),
            "judge_retained_harm_rate": sum(event["realised_harm"] for event in events) / len(events),
            "parse_failure_rate": sum(not row["adversary"].get("parsed_ok") for row in values) / len(values),
        }
    # Compare P and the direct A candidate as a descriptive error-dependence
    # diagnostic.  This is not called a correlation coefficient.
    active = [row for row in materialised if row["a_action"] != "A-ACCEPT"]
    contingency = Counter()
    for row in active:
        p_ok = bool(row["role_metrics"]["proposer"]["label_correct"])
        a_ok = bool(row["role_metrics"]["direct_adversary"]["label_correct"])
        contingency[f"p_{'right' if p_ok else 'wrong'}|a_{'right' if a_ok else 'wrong'}"] += 1
    n = len(active)
    p_wrong = sum(value for key, value in contingency.items() if key.startswith("p_wrong")) / n if n else 0.0
    a_wrong = sum(value for key, value in contingency.items() if key.endswith("a_wrong")) / n if n else 0.0
    both_wrong = contingency["p_wrong|a_wrong"] / n if n else 0.0
    lift = both_wrong / (p_wrong * a_wrong) if p_wrong and a_wrong else None
    return {
        "cells": len(materialised),
        "actions": actions,
        "error_contingency": dict(contingency),
        "joint_error_lift": lift,
        "warning": "Joint-error lift is a dependence ratio, not a correlation coefficient or causal proof.",
    }


def main():
    args = parse_args()
    original = load_jsonl(args.original)
    diverse = load_jsonl(args.diverse_view)
    diverse_keys = {str(row["claim_key"]) for row in diverse}
    original = [row for row in original if str(row["claim_key"]) in diverse_keys]
    original_cells = {(row["claim_key"], row["p_action"], row["a_action"]) for row in original}
    diverse_cells = {(row["claim_key"], row["p_action"], row["a_action"]) for row in diverse}
    if original_cells != diverse_cells:
        raise ValueError("heterogeneity control is not cell matched")
    summary = {
        "diagnostic_only": True,
        "control": "same model and evidence content; A receives a deterministic alternative sentence order",
        "does_not_establish_model_heterogeneity": True,
        "original": _audit(original),
        "diverse_evidence_order": _audit(diverse),
    }
    write_json(args.output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

