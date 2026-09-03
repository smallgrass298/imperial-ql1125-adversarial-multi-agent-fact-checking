"""Paired audit of same-P homogeneous versus different-model A reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict

from .config import A_ACTIONS, P_ACTIONS
from .io_utils import load_jsonl, write_json
from .payoff import materialise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--homogeneous", required=True)
    parser.add_argument("--heterogeneous", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _hash_report(report) -> str:
    return hashlib.sha256(str((report or {}).get("raw_output", "")).encode()).hexdigest()


def _cell_key(row):
    return str(row["claim_key"]), str(row["p_action"]), str(row["a_action"])


def _mean(values):
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _contingency(rows):
    counts = Counter()
    for row in rows:
        p_ok = bool(row["role_metrics"]["proposer"]["label_correct"])
        a_ok = bool(row["role_metrics"]["direct_adversary"]["label_correct"])
        counts[f"p_{'right' if p_ok else 'wrong'}|a_{'right' if a_ok else 'wrong'}"] += 1
    n = len(rows)
    p_wrong = sum(value for key, value in counts.items() if key.startswith("p_wrong")) / n if n else 0.0
    a_wrong = sum(value for key, value in counts.items() if key.endswith("a_wrong")) / n if n else 0.0
    both_wrong = counts["p_wrong|a_wrong"] / n if n else 0.0
    return {
        "counts": dict(counts),
        "joint_error_lift": both_wrong / (p_wrong * a_wrong) if p_wrong and a_wrong else None,
        "warning": "Joint-error lift is a dependence diagnostic, not causal proof.",
    }


def _summarise(rows):
    by_action = defaultdict(list)
    for row in rows:
        by_action[str(row["a_action"])].append(row)
    actions = {}
    for action, values in sorted(by_action.items()):
        events = [row["outcome"]["public"]["events"] for row in values]
        actions[action] = {
            "cells": len(values),
            "parse_failure_rate": _mean(not row["adversary"].get("parsed_ok") for row in values),
            "proposal_rate": _mean(event["a_proposed_change"] for event in events),
            "direct_benefit_rate": _mean(event["direct_candidate_benefit"] for event in events),
            "direct_harm_rate": _mean(event["direct_candidate_harm"] for event in events),
            "judge_retained_benefit_rate": _mean(event["realised_benefit"] for event in events),
            "judge_retained_harm_rate": _mean(event["realised_harm"] for event in events),
            "mean_direct_contribution": _mean(
                row["payoffs"]["features"]["direct_contribution"] for row in values
            ),
            "mean_realised_contribution": _mean(
                row["payoffs"]["features"]["realised_contribution"] for row in values
            ),
        }
    label_rows = [row for row in rows if row["a_action"] == "A-LABEL-CHALLENGE"]
    return {"actions": actions, "label_error_dependence": _contingency(label_rows)}


def _candidate_oracle(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(str(row["claim_key"]), str(row["p_action"]))].append(row)
    values = {}
    for key, cells in grouped.items():
        values[key] = max(
            float(row["payoffs"]["features"]["direct_a_task_value"])
            for row in cells
        )
    return values


def audit(homogeneous_raw, heterogeneous_raw):
    homo_all = {_cell_key(row): row for row in homogeneous_raw}
    hetero_raw = {_cell_key(row): row for row in heterogeneous_raw}
    if len(hetero_raw) != len(heterogeneous_raw):
        raise ValueError("duplicate heterogeneous cells")
    if not hetero_raw or set(hetero_raw) - set(homo_all):
        raise ValueError("heterogeneous cells are empty or not matched to homogeneous cells")
    claims = {key[0] for key in hetero_raw}
    expected = len(P_ACTIONS) * len(A_ACTIONS)
    if any(sum(key[0] == claim for key in hetero_raw) != expected for claim in claims):
        raise ValueError("heterogeneous control lacks a complete 2x3 matrix")

    homo_raw = {key: homo_all[key] for key in hetero_raw}
    a_models_homo, a_models_hetero, j_models_homo, j_models_hetero = set(), set(), set(), set()
    for key in sorted(hetero_raw):
        left, right = homo_raw[key], hetero_raw[key]
        if (
            left.get("statement") != right.get("statement")
            or left.get("numbered_ruling") != right.get("numbered_ruling")
            or left.get("offline_targets") != right.get("offline_targets")
            or _hash_report(left.get("proposer")) != _hash_report(right.get("proposer"))
        ):
            raise ValueError(f"non-model confound in matched cell {key}")
        a_models_homo.add((left.get("models") or {}).get("A"))
        a_models_hetero.add((right.get("models") or {}).get("A"))
        j_models_homo.add((left.get("models") or {}).get("J"))
        j_models_hetero.add((right.get("models") or {}).get("J"))
    if len(a_models_homo) != 1 or len(a_models_hetero) != 1 or a_models_homo == a_models_hetero:
        raise ValueError("A model identity is not a single genuine heterogeneous intervention")
    if len(j_models_homo) != 1 or j_models_homo != j_models_hetero:
        raise ValueError("Judge model changed; the A-only causal contrast is confounded")

    homo = {key: materialise(row) for key, row in homo_raw.items()}
    hetero = {key: materialise(row) for key, row in hetero_raw.items()}
    active_keys = [key for key in sorted(hetero) if key[2] != "A-ACCEPT"]
    disagreement = {
        "active_cells": len(active_keys),
        "different_direct_label_rate": _mean(
            homo[key]["adversary"].get("label") != hetero[key]["adversary"].get("label")
            for key in active_keys
        ),
        "different_direct_evidence_rate": _mean(
            set(homo[key]["adversary"].get("evidence", []))
            != set(hetero[key]["adversary"].get("evidence", []))
            for key in active_keys
        ),
        "different_proposal_decision_rate": _mean(
            homo[key]["outcome"]["public"]["events"]["a_proposed_change"]
            != hetero[key]["outcome"]["public"]["events"]["a_proposed_change"]
            for key in active_keys
        ),
    }
    homo_oracle = _candidate_oracle(homo.values())
    hetero_oracle = _candidate_oracle(hetero.values())
    baselines = {}
    for claim in claims:
        for p_action in P_ACTIONS:
            key = (claim, p_action)
            accept = homo[(claim, p_action, "A-ACCEPT")]
            baselines[key] = float(accept["payoffs"]["features"]["p_task_value"])
    union = {key: max(homo_oracle[key], hetero_oracle[key]) for key in homo_oracle}
    opportunity = {
        "claim_p_contexts": len(homo_oracle),
        "homogeneous_candidate_oracle_gain_over_p": _mean(
            homo_oracle[key] - baselines[key] for key in homo_oracle
        ),
        "heterogeneous_candidate_oracle_gain_over_p": _mean(
            hetero_oracle[key] - baselines[key] for key in homo_oracle
        ),
        "union_candidate_oracle_gain_over_p": _mean(
            union[key] - baselines[key] for key in homo_oracle
        ),
        "union_gain_over_homogeneous_oracle": _mean(
            union[key] - homo_oracle[key] for key in homo_oracle
        ),
        "contexts_where_different_model_adds_unique_value": sum(
            hetero_oracle[key] > homo_oracle[key] + 1.0e-12 for key in homo_oracle
        ),
    }
    return {
        "diagnostic_only": True,
        "true_model_heterogeneity": True,
        "causal_contrast": "same claim, evidence, exact P report and Judge model; only A model changes",
        "claims": len(claims),
        "cells": len(hetero),
        "models": {
            "homogeneous_A": next(iter(a_models_homo)),
            "heterogeneous_A": next(iter(a_models_hetero)),
            "fixed_J": next(iter(j_models_homo)),
        },
        "matched_input_checks": {
            "exact_P_report_hash": True,
            "same_claim_and_evidence": True,
            "same_offline_targets": True,
            "same_J_model": True,
        },
        "homogeneous": _summarise(list(homo.values())),
        "heterogeneous": _summarise(list(hetero.values())),
        "paired_output_diversity": disagreement,
        "candidate_opportunity": opportunity,
        "interpretation": (
            "A positive union gain shows complementary candidate generation from the different A model. "
            "It does not by itself show that a deployable gold-free selector can identify those candidates."
        ),
    }


def main():
    args = parse_args()
    summary = audit(load_jsonl(args.homogeneous), load_jsonl(args.heterogeneous))
    write_json(args.output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

