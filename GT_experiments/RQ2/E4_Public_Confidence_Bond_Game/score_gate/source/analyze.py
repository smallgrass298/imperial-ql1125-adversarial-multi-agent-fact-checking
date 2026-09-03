"""Train-only selection and frozen validation for V13.3.

The generated A report is a counterfactual candidate, not an action.  This
module converts it into ACCEPT or CHALLENGE with one score/evidence rule whose
parameters are selected only from clean train.  Gold is consulted only after
the public outcome has been frozen by ``materialise``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from game_theory_experiments_v13_bonded_paj.analyze import (
    _apply_frozen_bond_policy,
    _compare_with_a3,
    _oof_bond_decisions,
    _raw_selected,
    calibration_rows,
    group_cells,
    load_jsonl,
    matched_a3_summary,
    write_json,
)
from game_theory_experiments_v13_bonded_paj.confidence import fit_bond_policy
from game_theory_experiments_v13_bonded_paj.metrics import evaluate, task_deltas
from game_theory_experiments_v13_bonded_paj.payoffs import materialise
from game_theory_experiments_v13_bonded_paj.payoffs import judge_linear_scores

from . import SCHEMA_VERSION
from .adversary import parse_candidate
from .config import (
    ARTIFACT_DIR,
    HIGH_EXTRA_GAP_GRID,
    JUDGE_MARGIN_GRID,
    LOW_GAP_GRID,
    MATCHED_A3_DIR,
    MAX_CANDIDATE_PARSE_FAILURE_RATE,
    MAX_JUDGE_PARSE_FAILURE_RATE,
    MAX_A_EVIDENCE,
    MAX_JUDGE_HARM_GRID,
    MAX_TASK_LOSS,
    MIN_JUDGE_CORE_GRID,
    MIN_OVERRIDE_PRECISION,
    MIN_SUPPORT_GRID,
    ROLLOUT_DIR,
)


EPS = 1.0e-12


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--matched-a3-valid", default=str(MATCHED_A3_DIR / "valid_matched_a3.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=133)
    return parser.parse_args()


def config_grid() -> list[dict[str, float]]:
    result = []
    for low, extra, support, margin, core, harm in itertools.product(
        LOW_GAP_GRID, HIGH_EXTRA_GAP_GRID, MIN_SUPPORT_GRID, JUDGE_MARGIN_GRID,
        MIN_JUDGE_CORE_GRID, MAX_JUDGE_HARM_GRID,
    ):
        result.append({
            "low_support_gap": float(low),
            "high_support_gap": float(low + extra),
            "minimum_candidate_support": float(support),
            "judge_margin": float(margin),
            "minimum_judge_core": float(core),
            "maximum_judge_harm": float(harm),
            "maximum_a_evidence": float(MAX_A_EVIDENCE),
        })
    return result


def _candidate(row: Mapping[str, Any]) -> dict:
    candidate = dict(row.get("adversary_candidate") or {})
    # V13.3.1 can repair the harmless same-label protocol error offline.  The
    # raw model output is retained in every rollout, so this does not require
    # another LLM call.  Alternative-label reports remain subject to all
    # original evidence and Judge gates.
    if not candidate.get("parsed_ok") and candidate.get("raw_output"):
        repaired = parse_candidate(
            str(candidate["raw_output"]),
            row.get("proposer") or {},
            row.get("visible_evidence_indices", []),
            str(row.get("bond", "")),
        )
        if repaired.get("parsed_ok"):
            for key in ("prompt_tokens", "generated_tokens", "latency_s", "retry_called"):
                if key in candidate:
                    repaired[key] = candidate[key]
            repaired["offline_protocol_repair"] = "same_label_audit_explanation"
            candidate = repaired
    return candidate


def gate_trace(row: Mapping[str, Any], config: Mapping[str, float]) -> dict[str, Any]:
    p = row.get("proposer") or {}
    a = _candidate(row)
    bond = str(row.get("bond", "")).upper()
    threshold = (
        float(config["high_support_gap"])
        if "HIGH" in bond else float(config["low_support_gap"])
    )
    judge = row.get("counterfactual_judge")
    judge_scores = (judge or {}).get("scores") or {}
    a_dimensions = judge_scores.get("A") or judge_scores.get("a") or {}
    p_dimensions = judge_scores.get("P") or judge_scores.get("p") or {}
    try:
        a_core = float(a_dimensions.get("K", 0.0))
        a_harm = float(a_dimensions.get("H", 5.0))
        p_score, a_score = judge_linear_scores(judge)
        judge_advantage = (
            float(a_score) - float(p_score)
            if p_score is not None and a_score is not None else -math.inf
        )
    except (TypeError, ValueError):
        a_core, a_harm, judge_advantage = 0.0, 5.0, -math.inf
    checks = {
        "candidate_parsed": bool(a.get("parsed_ok") and a.get("protocol_valid", True)),
        "different_label": int(a.get("label", -1)) in {0, 1, 2}
        and int(a.get("label", -1)) != int(p.get("label", -2)),
        "minimum_support": float(a.get("candidate_support", -1.0))
        >= float(config["minimum_candidate_support"]),
        "support_gap": float(a.get("support_gap", -1.0)) >= threshold,
        "atomic_target": str(a.get("target_atomic_fact", "")).upper()
        not in {"", "NONE", "CLAIM", "LABEL"},
        "direct_counterevidence": bool(a.get("counterevidence") or a.get("decisive_evidence")),
        "judge_available": bool(judge and judge.get("parsed_ok")),
        "judge_core_correctness": a_core >= float(config.get("minimum_judge_core", 0.0)),
        "judge_harm_risk": a_harm <= float(config.get("maximum_judge_harm", 5.0)),
        "judge_score_margin": judge_advantage >= float(config.get("judge_margin", 0.0)),
        "evidence_not_overlong": len(set(a.get("evidence", [])))
        <= int(config.get("maximum_a_evidence", MAX_A_EVIDENCE)),
    }
    eligible = all(checks.values())
    return {
        "checks": checks,
        "eligible_for_judge": eligible,
        "required_support_gap": threshold,
        "observed_support_gap": float(a.get("support_gap", -1.0)),
        "candidate_support": float(a.get("candidate_support", -1.0)),
        "judge_core": a_core,
        "judge_harm": a_harm,
        "judge_advantage": judge_advantage,
    }


def _accept_adversary(row: Mapping[str, Any], trace: Mapping[str, Any]) -> dict:
    p, candidate = row["proposer"], _candidate(row)
    return {
        "role": "Adversary",
        "strategy": "SCORE_GATED_ACCEPT",
        "action": "ACCEPT",
        "decision": "ACCEPT",
        "label": int(p["label"]),
        "evidence": sorted({int(value) for value in p.get("evidence", [])}),
        "target_atomic_fact": "NONE",
        "target_importance": "NONE",
        "error_type": "NONE",
        "decisive_evidence": [],
        "reason": "The independently scored audit did not pass the frozen challenge gate.",
        "parsed_ok": True,
        "protocol_valid": True,
        "citations_valid": True,
        "protocol_failure_reasons": [],
        "score_gate": dict(trace),
        # A's audit is part of the deployed protocol even when it accepts.
        "prompt_tokens": int(candidate.get("prompt_tokens", 0)),
        "generated_tokens": int(candidate.get("generated_tokens", 0)),
        "latency_s": float(candidate.get("latency_s", 0.0)),
        "retry_called": bool(candidate.get("retry_called", False)),
    }


def deploy(row: Mapping[str, Any], config: Mapping[str, float]) -> dict:
    """Freeze a public action and Judge decision without inspecting gold."""
    value = copy.deepcopy(dict(row))
    trace = gate_trace(value, config)
    if trace["eligible_for_judge"]:
        adversary = _candidate(value)
        adversary.update({
            "role": "Adversary",
            "strategy": "SCORE_GATED_CHALLENGE",
            "action": "CHALLENGE",
            "decision": "CHALLENGE",
            "target_importance": "CORE",
            "error_type": "EVIDENCE_GROUNDED_LABEL_CONTRADICTION",
            "score_gate": trace,
        })
        value["adversary"] = adversary
        value["judge"] = value.get("counterfactual_judge")
    else:
        value["adversary"] = _accept_adversary(value, trace)
        value["judge"] = None
    value["deployed_policy"] = dict(config)
    return materialise(value, margin=float(config["judge_margin"]))


def accept_control(row: Mapping[str, Any], config: Mapping[str, float]) -> dict:
    value = copy.deepcopy(dict(row))
    trace = gate_trace(value, config)
    value["adversary"] = _accept_adversary(value, trace)
    value["judge"] = None
    value["deployed_policy"] = {**dict(config), "forced_action": "ACCEPT"}
    return materialise(value, margin=float(config["judge_margin"]))


def candidate_diagnostics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    candidates = [_candidate(row) for row in rows]
    parsed = [candidate for candidate in candidates if candidate.get("parsed_ok")]
    alternatives = [
        (row, candidate) for row, candidate in zip(rows, candidates)
        if candidate.get("parsed_ok")
        and int(candidate.get("label", -1)) != int((row.get("proposer") or {}).get("label", -2))
    ]
    judges = [row.get("counterfactual_judge") for row, _ in alternatives]
    return {
        "cells": len(rows),
        "candidate_parse_failure_rate": 1.0 - len(parsed) / len(rows) if rows else 1.0,
        "alternative_label_rate": len(alternatives) / len(rows) if rows else 0.0,
        "mean_support_gap_among_alternatives": (
            sum(float(candidate.get("support_gap", 0.0)) for _, candidate in alternatives)
            / len(alternatives) if alternatives else 0.0
        ),
        "counterfactual_judge_parse_failure_rate": (
            sum(not bool(judge and judge.get("parsed_ok")) for judge in judges) / len(judges)
            if judges else 0.0
        ),
        "gold_used": False,
    }


def summarise(raw_rows: Sequence[Mapping[str, Any]], config: Mapping[str, float]) -> dict[str, Any]:
    records = [deploy(row, config) for row in raw_rows]
    controls = [accept_control(row, config) for row in raw_rows]
    game, same_p, accept = evaluate(records), evaluate(records, source="proposer"), evaluate(controls)
    delta = task_deltas(game, same_p)
    behaviour = game["behaviour"]
    candidate_diag = candidate_diagnostics(raw_rows)
    hard_checks = {
        "accuracy_safe": delta["accuracy"] >= -MAX_TASK_LOSS - EPS,
        "macro_f1_safe": delta["macro_f1"] >= -MAX_TASK_LOSS - EPS,
        "evidence_f1_safe": delta["evidence_f1"] >= -MAX_TASK_LOSS - EPS,
        "fever_joint_safe": delta["fever_joint"] >= -MAX_TASK_LOSS - EPS,
        "candidate_parse_safe": candidate_diag["candidate_parse_failure_rate"]
        <= MAX_CANDIDATE_PARSE_FAILURE_RATE + EPS,
        "judge_parse_safe": behaviour["judge_parse_failure_rate"]
        <= MAX_JUDGE_PARSE_FAILURE_RATE + EPS,
        "override_precision_safe": (
            behaviour["override_precision"] >= MIN_OVERRIDE_PRECISION - EPS
            if behaviour["a_selection_rate"] > 0 else True
        ),
    }
    effectiveness = {
        "both_a_actions_used": behaviour["a_challenge_rate"] > 0.0
        and behaviour["a_accept_rate"] > 0.0,
        "at_least_one_override": behaviour["a_selection_rate"] > 0.0,
        "at_least_one_task_gain": max(
            delta["accuracy"], delta["macro_f1"], delta["evidence_f1"], delta["fever_joint"]
        ) > EPS,
        "joint_utility_beats_accept": game["mean_joint_utility"]
        >= accept["mean_joint_utility"] - EPS,
    }
    return {
        "config": dict(config),
        "same_p": same_p,
        "accept_control": accept,
        "game": game,
        "game_minus_same_p": delta,
        "candidate_diagnostics": candidate_diag,
        "hard_safety_checks": hard_checks,
        "effectiveness_checks": effectiveness,
        "hard_safe": all(hard_checks.values()),
        "effective": all(effectiveness.values()),
        "records": records,
        "accept_records": controls,
    }


def _selection_key(value: Mapping[str, Any]) -> tuple:
    summary = value["summary"]
    cfg = value["config"]
    return (
        int(summary["hard_safe"] and summary["effective"]),
        int(summary["hard_safe"]),
        sum(summary["hard_safety_checks"].values()),
        summary["game"]["mean_joint_utility"],
        summary["game"]["evidence_f1"],
        cfg["high_support_gap"], cfg["low_support_gap"], cfg["judge_margin"],
    )


def select_config(rows: Sequence[Mapping[str, Any]], grid: Sequence[Mapping[str, float]] | None = None) -> dict:
    candidates = []
    for config in grid or config_grid():
        summary = summarise(rows, config)
        candidates.append({"config": dict(config), "summary": summary})
    selected = max(candidates, key=_selection_key)
    selected["selection_status"] = (
        "safe_effective_train_candidate" if selected["summary"]["hard_safe"] and selected["summary"]["effective"]
        else "no_safe_effective_candidate_diagnostic_only"
    )
    return selected


def _fold(key: str, folds: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % folds


def nested_oof(rows: Sequence[Mapping[str, Any]], folds: int, seed: int) -> tuple[dict, list[dict]]:
    rows = list(rows)
    selected_records, fold_policies = [], []
    for fold in range(folds):
        training = [row for row in rows if _fold(str(row["claim_key"]), folds, seed) != fold]
        heldout = [row for row in rows if _fold(str(row["claim_key"]), folds, seed) == fold]
        if not training or not heldout:
            continue
        selected = select_config(training)
        selected_records.extend(deploy(row, selected["config"]) for row in heldout)
        fold_policies.append({
            "fold": fold,
            "training_claims": len(training),
            "heldout_claims": len(heldout),
            "config": selected["config"],
            "selection_status": selected["selection_status"],
        })
    if len(selected_records) != len(rows):
        raise RuntimeError("nested grouped OOF did not cover every train claim")
    selected_records.sort(key=lambda row: str(row["claim_key"]))
    # Recreate the paired always-accept control for the exact OOF claims.
    by_key = {str(row["claim_key"]): row for row in rows}
    controls = []
    for record in selected_records:
        key = str(record["claim_key"])
        controls.append(accept_control(by_key[key], record["deployed_policy"]))
    game, same_p, accept = evaluate(selected_records), evaluate(selected_records, source="proposer"), evaluate(controls)
    delta = task_deltas(game, same_p)
    diag = candidate_diagnostics(rows)
    behaviour = game["behaviour"]
    hard = {
        "accuracy_safe": delta["accuracy"] >= -MAX_TASK_LOSS - EPS,
        "macro_f1_safe": delta["macro_f1"] >= -MAX_TASK_LOSS - EPS,
        "evidence_f1_safe": delta["evidence_f1"] >= -MAX_TASK_LOSS - EPS,
        "fever_joint_safe": delta["fever_joint"] >= -MAX_TASK_LOSS - EPS,
        "candidate_parse_safe": diag["candidate_parse_failure_rate"] <= MAX_CANDIDATE_PARSE_FAILURE_RATE + EPS,
        "judge_parse_safe": behaviour["judge_parse_failure_rate"] <= MAX_JUDGE_PARSE_FAILURE_RATE + EPS,
        "override_precision_safe": behaviour["override_precision"] >= MIN_OVERRIDE_PRECISION - EPS
        if behaviour["a_selection_rate"] > 0 else True,
    }
    effective = {
        "both_a_actions_used": behaviour["a_challenge_rate"] > 0 and behaviour["a_accept_rate"] > 0,
        "at_least_one_override": behaviour["a_selection_rate"] > 0,
        "at_least_one_task_gain": max(delta["accuracy"], delta["macro_f1"], delta["evidence_f1"], delta["fever_joint"]) > EPS,
        "joint_utility_beats_accept": game["mean_joint_utility"] >= accept["mean_joint_utility"] - EPS,
    }
    summary = {
        "game": game, "same_p": same_p, "accept_control": accept,
        "game_minus_same_p": delta, "candidate_diagnostics": diag,
        "hard_safety_checks": hard, "effectiveness_checks": effective,
        "hard_safe": all(hard.values()), "effective": all(effective.values()),
        "fold_policies": fold_policies,
    }
    return summary, selected_records


def payoff_diagnostic(game: Mapping[str, Mapping[str, Mapping[str, Any]]], config: Mapping[str, float]) -> dict:
    matrix = {}
    for bond in ("HIGH-BOND", "LOW-BOND"):
        raw = [game[key][bond] for key in sorted(game)]
        for action in ("A-SCORE-GATED", "A-ACCEPT"):
            records = (
                [deploy(row, config) for row in raw]
                if action == "A-SCORE-GATED" else [accept_control(row, config) for row in raw]
            )
            metrics = evaluate(records)
            matrix[f"{bond}|{action}"] = {
                "proposer_utility": metrics["mean_proposer_utility"],
                "adversary_utility": metrics["mean_adversary_utility"],
                "joint_utility": metrics["mean_joint_utility"],
                "task_metrics": metrics,
            }
    a_best = {}
    for bond in ("HIGH-BOND", "LOW-BOND"):
        a_best[bond] = max(
            ("A-SCORE-GATED", "A-ACCEPT"),
            key=lambda action: matrix[f"{bond}|{action}"]["adversary_utility"],
        )
    p_best = max(
        ("HIGH-BOND", "LOW-BOND"),
        key=lambda bond: matrix[f"{bond}|{a_best[bond]}"]["proposer_utility"],
    )
    return {
        "matrix": matrix,
        "aggregate_best_response_candidate": {"p_bond": p_best, "a_policy": a_best[p_best]},
        "a_best_response_after_each_bond": a_best,
        "scope_note": (
            "Restricted aggregate best-response diagnostic only. This is not a Nash/SPNE proof "
            "for the claim-conditional language policy."
        ),
    }


def analyse(train_rows: Sequence[Mapping[str, Any]], valid_rows: Sequence[Mapping[str, Any]],
            matched_a3_valid: Sequence[Mapping[str, Any]] = (), folds: int = 5, seed: int = 133):
    train_game, valid_game = group_cells(train_rows), group_cells(valid_rows)
    bond_policy = fit_bond_policy(calibration_rows(train_game), n_folds=folds, seed=seed)
    oof_decisions = _oof_bond_decisions(bond_policy)
    oof_raw = _raw_selected(train_game, oof_decisions)
    oof_summary, oof_records = nested_oof(oof_raw, folds, seed + 17)

    final_selection = select_config(oof_raw)
    frozen_config = final_selection["config"]
    train_decisions = _apply_frozen_bond_policy(train_game, bond_policy)
    valid_decisions = _apply_frozen_bond_policy(valid_game, bond_policy)
    train_raw = _raw_selected(train_game, train_decisions)
    valid_raw = _raw_selected(valid_game, valid_decisions)
    train_summary = summarise(train_raw, frozen_config)
    valid_summary = summarise(valid_raw, frozen_config)
    valid_records = valid_summary["records"]

    a3_summary, a3_finals = matched_a3_summary(matched_a3_valid, valid_game)
    a3_comparison = _compare_with_a3(valid_records, valid_game, a3_summary, a3_finals)
    bond_counts = Counter(record["p_bond"] for record in oof_records)
    readiness = {
        "train_oof_hard_safe": bool(oof_summary["hard_safe"]),
        "train_oof_effective": bool(oof_summary["effective"]),
        "validation_hard_safe": bool(valid_summary["hard_safe"]),
        "validation_effective": bool(valid_summary["effective"]),
        "both_bonds_used_train_oof": all(bond_counts.get(bond, 0) > 0 for bond in ("HIGH-BOND", "LOW-BOND")),
        "matched_a3_available_and_safe": bool(a3_comparison.get("all_checks_pass")),
    }
    ready = all(readiness.values())
    summary = {
        "schema_version": SCHEMA_VERSION,
        "game_name": "A3-GT V13.3 Score-Gated Sequential PAJ",
        "mechanism": (
            "P emits one strong report and a calibrated public HIGH/LOW confidence bond. "
            "A independently scores all labels and supplies counterevidence but does not choose "
            "ACCEPT/CHALLENGE. A train-frozen score gate decides whether one bond-blind linear "
            "Judge compares P and A."
        ),
        "selection_policy": "nested grouped clean-train OOF; validation rejects but never tunes",
        "frozen_config": frozen_config,
        "final_train_selection_status": final_selection["selection_status"],
        "train_nested_oof": oof_summary,
        "train_full_frozen": {key: value for key, value in train_summary.items() if key not in {"records", "accept_records"}},
        "validation_frozen": {key: value for key, value in valid_summary.items() if key not in {"records", "accept_records"}},
        "matched_a3_validation": a3_comparison,
        "restricted_game_diagnostic": payoff_diagnostic(train_game, frozen_config),
        "readiness_checks": readiness,
        "ready_for_test_candidate": ready,
        "no_test_was_run": True,
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "confidence_bonded_score_gated_sequential_paj",
        "bond_policy": bond_policy,
        "audit_gate": frozen_config,
        "ready_for_test": ready,
    }
    records = {"validation": valid_records, "train_oof": oof_records}
    return summary, policy, records


def main():
    args = parse_args()
    train = load_jsonl(args.train)
    valid = load_jsonl(args.valid)
    a3 = load_jsonl(args.matched_a3_valid, optional=True)
    summary, policy, records = analyse(train, valid, a3, args.folds, args.seed)
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_selected_records.json", records["validation"])
    write_json(artifact / "train_oof_selected_records.json", records["train_oof"])
    print(json.dumps({
        "frozen_config": summary["frozen_config"],
        "train_oof": summary["train_nested_oof"],
        "validation": summary["validation_frozen"],
        "matched_a3": summary["matched_a3_validation"],
        "readiness_checks": summary["readiness_checks"],
    }, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={summary['ready_for_test_candidate']}")
    print("No test job was submitted.")


if __name__ == "__main__":
    main()
