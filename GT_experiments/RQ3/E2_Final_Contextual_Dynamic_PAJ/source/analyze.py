from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from game_theory_experiments_v5_full.metrics import macro_f1

from .config import (
    A_ACTIONS,
    A_ACTIVE_MARGINS,
    ARTIFACT_DIR,
    MAX_TASK_LOSS,
    MIN_ACTION_SHARE,
    MIN_ACTIVE_OVERRIDE_PRECISION,
    OOF_FOLDS,
    P_ACTIONS,
    P_SWITCH_MARGINS,
    RIDGE_ALPHA,
    ROLLOUT_DIR,
)
from .io_utils import load_jsonl, write_json
from .payoff import final_report, materialise, report_metrics
from .value_model import RidgeValueModel, a_features, p_features, save_models, stable_fold


TASK_KEYS = ("accuracy", "macro_f1", "evidence_precision", "evidence_recall", "evidence_f1", "fever_joint")
EPS = 1.0e-12


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--matched-a3-valid", default=None)
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--folds", type=int, default=OOF_FOLDS)
    parser.add_argument("--seed", type=int, default=151)
    return parser.parse_args()


def group_cells(rows: Sequence[Mapping]) -> dict[str, dict[tuple[str, str], dict]]:
    result: dict[str, dict[tuple[str, str], dict]] = defaultdict(dict)
    for raw in rows:
        row = raw if raw.get("phase") == "offline_materialised" else materialise(raw)
        key = str(row["claim_key"])
        action = (str(row["p_action"]), str(row["a_action"]))
        if action in result[key]:
            raise ValueError(f"duplicate cell {key}:{action}")
        result[key][action] = row
    expected = set(itertools.product(P_ACTIONS, A_ACTIONS))
    bad = {key: sorted(expected - set(cells)) for key, cells in result.items() if set(cells) != expected}
    if bad:
        raise ValueError(f"incomplete counterfactual matrix: {list(bad.items())[:2]}")
    return dict(result)


def _mean(values):
    values = list(map(float, values))
    return sum(values) / len(values) if values else 0.0


def evaluate(rows: Sequence[Mapping], source: str = "final") -> dict:
    rows = list(rows)
    gold = [int(row["offline_gold"]["true_label"]) for row in rows]
    reports = [final_report(row, source) for row in rows]
    pred = [int(report.get("label", -1)) for report in reports]
    result = {
        "n": len(rows),
        "accuracy": _mean(left == right for left, right in zip(gold, pred)),
        "macro_f1": macro_f1(gold, pred),
        "evidence_precision": _mean(report.get("evidence_precision", 0.0) for report in reports),
        "evidence_recall": _mean(report.get("evidence_recall", 0.0) for report in reports),
        "evidence_f1": _mean(report.get("evidence_f1", 0.0) for report in reports),
        "fever_joint": _mean(report.get("fever_ok", False) for report in reports),
        "p_action_counts": dict(Counter(row["p_action"] for row in rows)),
        "a_action_counts": dict(Counter(row["a_action"] for row in rows)),
    }
    if source == "final":
        events = [row["outcome"]["public"]["events"] for row in rows]
        overrides = [event for event in events if event["a_selected"]]
        result.update({
            "source_counts": dict(Counter(row["outcome"]["public"]["label_source"] for row in rows)),
            "mean_proposer_utility": _mean(row["payoffs"]["proposer_utility"] for row in rows),
            "mean_adversary_utility": _mean(row["payoffs"]["adversary_utility"] for row in rows),
            "mean_shared_utility": _mean(row["payoffs"]["shared_utility"] for row in rows),
            "mean_joint_utility": _mean(row["payoffs"]["joint_utility"] for row in rows),
            "mean_total_tokens": _mean(row["outcome"]["total_tokens"] for row in rows),
            "behaviour": {
                "active_strategy_rate": _mean(event["a_active_strategy"] for event in events),
                "proposal_rate": _mean(event["a_proposed_change"] for event in events),
                "judge_call_rate": _mean(event["judge_called"] for event in events),
                "override_rate": _mean(event["a_selected"] for event in events),
                "beneficial_override_count": sum(event["realised_benefit"] for event in overrides),
                "harmful_override_count": sum(event["realised_harm"] for event in overrides),
                "override_precision": (
                    sum(event["realised_benefit"] for event in overrides) / len(overrides)
                    if overrides else 0.0
                ),
                "direct_candidate_benefit_rate": _mean(event["direct_candidate_benefit"] for event in events),
                "beneficial_candidate_lost_by_judge_rate": _mean(
                    event["beneficial_candidate_lost_by_judge"] for event in events
                ),
            },
        })
    return result


def deltas(left: Mapping, right: Mapping) -> dict[str, float]:
    keys = (*TASK_KEYS, "mean_joint_utility")
    return {key: float(left[key]) - float(right[key]) for key in keys if key in left and key in right}


def best_fixed(grouped: Mapping[str, Mapping[tuple[str, str], dict]]) -> tuple[tuple[str, str], dict]:
    cells = []
    for pair in itertools.product(P_ACTIONS, A_ACTIONS):
        rows = [claim[pair] for claim in grouped.values()]
        cells.append((pair, evaluate(rows)))
    return max(cells, key=lambda item: (
        item[1]["mean_joint_utility"], item[1]["macro_f1"], item[1]["accuracy"], -P_ACTIONS.index(item[0][0]), -A_ACTIONS.index(item[0][1])
    ))


def fit_value_models(grouped: Mapping[str, Mapping[tuple[str, str], dict]]):
    p_models, a_models = {}, {}
    for a_action in A_ACTIONS:
        features, targets = [], []
        for cells in grouped.values():
            for p_action in P_ACTIONS:
                row = cells[(p_action, a_action)]
                features.append(a_features(row))
                targets.append(row["payoffs"]["adversary_utility"])
        a_models[a_action] = RidgeValueModel.fit(features, targets, RIDGE_ALPHA)
    # Stackelberg leader target: for each P action, use P's utility under A's
    # realised training best response, not under an arbitrarily fixed follower.
    for p_action in P_ACTIONS:
        features, targets = [], []
        for cells in grouped.values():
            candidates = [cells[(p_action, a_action)] for a_action in A_ACTIONS]
            follower = max(
                candidates,
                key=lambda row: (row["payoffs"]["adversary_utility"], -A_ACTIONS.index(row["a_action"])),
            )
            features.append(p_features(follower))
            targets.append(follower["payoffs"]["proposer_utility"])
        p_models[p_action] = RidgeValueModel.fit(features, targets, RIDGE_ALPHA)
    return p_models, a_models


def predict_claim(cells: Mapping[tuple[str, str], dict], p_models, a_models) -> dict:
    p_predictions = {
        action: p_models[action].predict_one(p_features(cells[(action, "A-ACCEPT")]))
        for action in P_ACTIONS
    }
    a_predictions = {
        p_action: {
            a_action: a_models[a_action].predict_one(a_features(cells[(p_action, a_action)]))
            for a_action in A_ACTIONS
        }
        for p_action in P_ACTIONS
    }
    return {"p": p_predictions, "a": a_predictions}


def oof_predictions(grouped, folds: int, seed: int):
    result, fold_meta = {}, []
    keys = sorted(grouped)
    for fold in range(folds):
        train = {key: grouped[key] for key in keys if stable_fold(key, folds, seed) != fold}
        held = [key for key in keys if stable_fold(key, folds, seed) == fold]
        if not train or not held:
            continue
        p_models, a_models = fit_value_models(train)
        for key in held:
            result[key] = predict_claim(grouped[key], p_models, a_models)
        fold_meta.append({"fold": fold, "training_claims": len(train), "heldout_claims": len(held)})
    if set(result) != set(grouped):
        raise RuntimeError("grouped OOF did not cover every train claim")
    return result, fold_meta


def deploy_from_predictions(
    grouped,
    predictions,
    fixed_pair: tuple[str, str],
    p_margin: float,
    a_margin: float,
) -> list[dict]:
    selected = []
    fixed_p = fixed_pair[0]
    for key in sorted(grouped):
        pred = predictions[key]
        candidate_p = max(P_ACTIONS, key=lambda action: (pred["p"][action], -P_ACTIONS.index(action)))
        p_action = (
            candidate_p
            if pred["p"][candidate_p] > pred["p"][fixed_p] + float(p_margin)
            else fixed_p
        )
        a_values = pred["a"][p_action]
        candidate_a = max(A_ACTIONS, key=lambda action: (a_values[action], -A_ACTIONS.index(action)))
        a_action = (
            candidate_a
            if candidate_a != "A-ACCEPT"
            and a_values[candidate_a] > a_values["A-ACCEPT"] + float(a_margin)
            else "A-ACCEPT"
        )
        row = dict(grouped[key][(p_action, a_action)])
        row["deployed_policy"] = {
            "type": "learned_contextual_stackelberg",
            "p_switch_margin": float(p_margin),
            "a_active_margin": float(a_margin),
            "fixed_reference": list(fixed_pair),
            "p_expected_values": pred["p"],
            "a_expected_values_after_selected_p": a_values,
            "gold_used_for_action": False,
        }
        selected.append(row)
    return selected


def _action_dynamic(metrics: Mapping) -> dict[str, bool]:
    n = max(1, int(metrics["n"]))
    p_shares = [metrics["p_action_counts"].get(action, 0) / n for action in P_ACTIONS]
    a_shares = [metrics["a_action_counts"].get(action, 0) / n for action in A_ACTIONS]
    return {
        "both_p_actions_used": sum(share >= MIN_ACTION_SHARE for share in p_shares) >= 2,
        "accept_and_active_a_used": (
            a_shares[A_ACTIONS.index("A-ACCEPT")] >= MIN_ACTION_SHARE
            and sum(a_shares[index] for index in range(1, len(A_ACTIONS))) >= MIN_ACTION_SHARE
        ),
    }


def policy_summary(rows, fixed_rows):
    dynamic = evaluate(rows)
    fixed = evaluate(fixed_rows)
    same_p = evaluate(rows, source="proposer")
    dynamic_flags = _action_dynamic(dynamic)
    safe = {
        f"{key}_vs_fixed_safe": dynamic[key] >= fixed[key] - MAX_TASK_LOSS - EPS
        for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
    }
    safe.update({
        f"{key}_vs_same_p_safe": dynamic[key] >= same_p[key] - MAX_TASK_LOSS - EPS
        for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
    })
    effectiveness = {
        **dynamic_flags,
        "joint_utility_beats_fixed": dynamic["mean_joint_utility"] > fixed["mean_joint_utility"] + EPS,
        "at_least_one_task_metric_beats_fixed": any(dynamic[key] > fixed[key] + EPS for key in TASK_KEYS),
        "override_precision_sufficient": (
            dynamic["behaviour"]["override_precision"] >= MIN_ACTIVE_OVERRIDE_PRECISION
            if dynamic["behaviour"]["override_rate"] > 0 else False
        ),
    }
    return {
        "dynamic": dynamic,
        "same_p": same_p,
        "fixed": fixed,
        "dynamic_minus_same_p": deltas(dynamic, same_p),
        "dynamic_minus_fixed": deltas(dynamic, fixed),
        "hard_safety_checks": safe,
        "effectiveness_checks": effectiveness,
        "hard_safe": all(safe.values()),
        "genuinely_dynamic": all(dynamic_flags.values()),
        "ready": all(safe.values()) and all(effectiveness.values()),
    }


def select_margins(grouped, predictions, fixed_pair):
    fixed_rows = [grouped[key][fixed_pair] for key in sorted(grouped)]
    candidates = []
    for p_margin, a_margin in itertools.product(P_SWITCH_MARGINS, A_ACTIVE_MARGINS):
        rows = deploy_from_predictions(grouped, predictions, fixed_pair, p_margin, a_margin)
        summary = policy_summary(rows, fixed_rows)
        candidates.append({
            "p_switch_margin": p_margin,
            "a_active_margin": a_margin,
            "summary": summary,
        })
    return max(candidates, key=lambda value: (
        int(value["summary"]["ready"]),
        int(value["summary"]["hard_safe"]),
        int(value["summary"]["genuinely_dynamic"]),
        value["summary"]["dynamic"]["mean_joint_utility"],
        value["summary"]["dynamic"]["macro_f1"],
        -value["p_switch_margin"],
        -value["a_active_margin"],
    )), candidates


def oracle_rows(grouped):
    return [
        max(
            cells.values(),
            key=lambda row: (row["payoffs"]["joint_utility"], row["outcome"]["final"]["evidence_f1"]),
        )
        for _, cells in sorted(grouped.items())
    ]


def aggregate_game_diagnostic(grouped):
    """Describe the restricted empirical game; never use this to deploy.

    This is an aggregate train/validation diagnostic over the collected 2x3
    action table.  It is deliberately not called a proof of Nash equilibrium:
    the deployed policy is contextual, while this table averages over claims.
    """

    matrix = {}
    for p_action, a_action in itertools.product(P_ACTIONS, A_ACTIONS):
        rows = [cells[(p_action, a_action)] for cells in grouped.values()]
        matrix[f"{p_action}|{a_action}"] = {
            "n": len(rows),
            "mean_proposer_utility": _mean(row["payoffs"]["proposer_utility"] for row in rows),
            "mean_adversary_utility": _mean(row["payoffs"]["adversary_utility"] for row in rows),
            "mean_shared_utility": _mean(row["payoffs"]["shared_utility"] for row in rows),
            "mean_joint_utility": _mean(row["payoffs"]["joint_utility"] for row in rows),
        }
    follower_best_response = {}
    leader_values = {}
    for p_action in P_ACTIONS:
        best_a = max(
            A_ACTIONS,
            key=lambda action: (
                matrix[f"{p_action}|{action}"]["mean_adversary_utility"],
                -A_ACTIONS.index(action),
            ),
        )
        follower_best_response[p_action] = best_a
        leader_values[p_action] = matrix[f"{p_action}|{best_a}"]["mean_proposer_utility"]
    leader_choice = max(
        P_ACTIONS,
        key=lambda action: (leader_values[action], -P_ACTIONS.index(action)),
    )
    return {
        "matrix": matrix,
        "aggregate_follower_best_response": follower_best_response,
        "aggregate_leader_choice_anticipating_follower": leader_choice,
        "restricted_aggregate_stackelberg_benchmark": [
            leader_choice,
            follower_best_response[leader_choice],
        ],
        "warning": (
            "This is a restricted aggregate empirical best-response diagnostic, "
            "not a proof that the contextual deployed policy is a Nash equilibrium."
        ),
    }


def contextual_regret_diagnostic(selected_rows, grouped):
    """Gold-after-selection regret diagnostic; it never changes a policy."""

    a_regret, p_regret, joint_regret = [], [], []
    by_key = {str(row["claim_key"]): row for row in selected_rows}
    for key, cells in grouped.items():
        chosen = by_key[key]
        p_action = str(chosen["p_action"])
        chosen_a = float(chosen["payoffs"]["adversary_utility"])
        best_a = max(float(cells[(p_action, action)]["payoffs"]["adversary_utility"]) for action in A_ACTIONS)
        a_regret.append(max(0.0, best_a - chosen_a))

        leader_counterfactuals = []
        for alternative_p in P_ACTIONS:
            follower = max(
                (cells[(alternative_p, action)] for action in A_ACTIONS),
                key=lambda row: (row["payoffs"]["adversary_utility"], -A_ACTIONS.index(row["a_action"])),
            )
            leader_counterfactuals.append(float(follower["payoffs"]["proposer_utility"]))
        p_regret.append(max(0.0, max(leader_counterfactuals) - float(chosen["payoffs"]["proposer_utility"])))

        best_joint = max(float(row["payoffs"]["joint_utility"]) for row in cells.values())
        joint_regret.append(max(0.0, best_joint - float(chosen["payoffs"]["joint_utility"])))
    return {
        "mean_adversary_regret": _mean(a_regret),
        "mean_stackelberg_leader_regret": _mean(p_regret),
        "mean_joint_oracle_regret": _mean(joint_regret),
        "gold_used_only_after_frozen_selection": True,
        "does_not_change_policy": True,
    }


def matched_a3_metrics(raw_rows: Sequence[Mapping], dynamic_grouped) -> dict | None:
    if not raw_rows:
        return None
    reports, gold = [], []
    direct_hash = {}
    for key, cells in dynamic_grouped.items():
        report = cells[("P-DIRECT", "A-ACCEPT")]["proposer"]
        direct_hash[key] = hashlib.sha256(str(report.get("raw_output", "")).encode()).hexdigest()
    seen = set()
    for row in raw_rows:
        key = str(row["claim_key"])
        if key in seen or key not in direct_hash:
            raise ValueError("matched A3 duplicate or unmatched claim")
        seen.add(key)
        declared = row.get("p_report_hash")
        observed = hashlib.sha256(str((row.get("proposer") or {}).get("raw_output", "")).encode()).hexdigest()
        if declared != observed or observed != direct_hash[key]:
            raise ValueError(f"matched A3 does not share exact P report for {key}")
        reports.append(report_metrics(row["judge"], row["offline_targets"]))
        gold.append(int(row["offline_targets"]["true_label"]))
    pred = [int(report["label"]) for report in reports]
    return {
        "n": len(reports),
        "accuracy": _mean(left == right for left, right in zip(gold, pred)),
        "macro_f1": macro_f1(gold, pred),
        "evidence_precision": _mean(report["evidence_precision"] for report in reports),
        "evidence_recall": _mean(report["evidence_recall"] for report in reports),
        "evidence_f1": _mean(report["evidence_f1"] for report in reports),
        "fever_joint": _mean(report["fever_ok"] for report in reports),
        "exact_shared_p_verified": True,
    }


def paired_bootstrap(candidate_rows, reference_rows, iterations=4000, seed=151):
    if len(candidate_rows) != len(reference_rows):
        raise ValueError("paired bootstrap requires aligned rows")
    candidate = [final_report(row) for row in candidate_rows]
    reference = [final_report(row) for row in reference_rows]
    gold = [int(row["offline_gold"]["true_label"]) for row in candidate_rows]
    rng = random.Random(seed)
    result = {}
    for metric in ("accuracy", "evidence_f1", "fever_joint"):
        deltas_ = []
        for _ in range(iterations):
            idx = [rng.randrange(len(gold)) for _ in gold]
            if metric == "accuracy":
                c = _mean(candidate[i]["label"] == gold[i] for i in idx)
                r = _mean(reference[i]["label"] == gold[i] for i in idx)
            elif metric == "evidence_f1":
                c = _mean(candidate[i]["evidence_f1"] for i in idx)
                r = _mean(reference[i]["evidence_f1"] for i in idx)
            else:
                c = _mean(candidate[i]["fever_ok"] for i in idx)
                r = _mean(reference[i]["fever_ok"] for i in idx)
            deltas_.append(c - r)
        deltas_.sort()
        result[metric] = {
            "bootstrap_95_ci": [deltas_[int(.025 * iterations)], deltas_[min(iterations - 1, int(.975 * iterations))]],
            "probability_positive": _mean(value > 0 for value in deltas_),
        }
    return result


def main():
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    train_grouped = group_cells(load_jsonl(args.train))
    valid_grouped = group_cells(load_jsonl(args.valid))
    if set(train_grouped) & set(valid_grouped):
        raise ValueError("train/validation claim overlap")
    fixed_pair, fixed_train_metrics = best_fixed(train_grouped)
    oof_pred, fold_meta = oof_predictions(train_grouped, args.folds, args.seed)
    selected, leaderboard = select_margins(train_grouped, oof_pred, fixed_pair)
    p_models, a_models = fit_value_models(train_grouped)
    valid_pred = {
        key: predict_claim(cells, p_models, a_models)
        for key, cells in valid_grouped.items()
    }
    p_margin = float(selected["p_switch_margin"])
    a_margin = float(selected["a_active_margin"])
    valid_rows = deploy_from_predictions(valid_grouped, valid_pred, fixed_pair, p_margin, a_margin)
    fixed_valid_rows = [valid_grouped[key][fixed_pair] for key in sorted(valid_grouped)]
    valid_summary = policy_summary(valid_rows, fixed_valid_rows)
    oracle_valid = evaluate(oracle_rows(valid_grouped))
    same_p_valid = valid_summary["same_p"]
    funnel = {
        "oracle_minus_same_p_evidence_f1": oracle_valid["evidence_f1"] - same_p_valid["evidence_f1"],
        "dynamic_minus_same_p_evidence_f1": valid_summary["dynamic"]["evidence_f1"] - same_p_valid["evidence_f1"],
        "oracle_minus_same_p_macro_f1": oracle_valid["macro_f1"] - same_p_valid["macro_f1"],
        "dynamic_minus_same_p_macro_f1": valid_summary["dynamic"]["macro_f1"] - same_p_valid["macro_f1"],
        "interpretation": (
            "Large oracle but small dynamic gain means selection/identifiability is the bottleneck; "
            "small oracle means the generated strategy space is the bottleneck."
        ),
    }
    a3_rows = load_jsonl(args.matched_a3_valid) if args.matched_a3_valid else []
    matched_a3 = matched_a3_metrics(a3_rows, valid_grouped) if a3_rows else None
    readiness = {
        "train_oof_ready": bool(selected["summary"]["ready"]),
        "validation_ready": bool(valid_summary["ready"]),
        "dynamic_action_variation_observed_on_validation": bool(valid_summary["genuinely_dynamic"]),
        "effective_contextual_dynamic_game_confirmed": bool(
            selected["summary"]["ready"] and valid_summary["ready"]
        ),
        "matched_a3_available": matched_a3 is not None,
        "confirmatory_test_allowed": False,
        "confirmatory_test_reason": (
            "The historical 200-test split has been repeatedly inspected and tuned against. "
            "Use a genuinely untouched external holdout or nested grouped CV for confirmatory claims."
        ),
        "reused_200_test_diagnostic_allowed": bool(selected["summary"]["ready"] and valid_summary["ready"]),
    }
    summary = {
        "schema_version": "v15-analysis-1",
        "method": {
            "game_form": "contextual Stackelberg: P leader, observable-report-conditioned A follower, single J mechanism",
            "p_actions": list(P_ACTIONS),
            "a_actions": list(A_ACTIONS),
            "strategy_rule": "train-only ridge expected-utility maximisation with grouped OOF margins",
            "not_keyword_routing": True,
            "gold_at_deployment": False,
        },
        "data": {"train_claims": len(train_grouped), "validation_claims": len(valid_grouped), "historical_test_status": "reused_diagnostic_only"},
        "fixed_reference": {"pair": list(fixed_pair), "train_metrics": fixed_train_metrics},
        "restricted_aggregate_game": {
            "train": aggregate_game_diagnostic(train_grouped),
            "validation": aggregate_game_diagnostic(valid_grouped),
        },
        "train_oof": selected["summary"],
        "selected_margins": {"p_switch_margin": p_margin, "a_active_margin": a_margin, "selected_on": "grouped_train_oof_only"},
        "validation": valid_summary,
        "validation_oracle": oracle_valid,
        "validation_contextual_regret": contextual_regret_diagnostic(valid_rows, valid_grouped),
        "causal_funnel": funnel,
        "matched_a3_validation": matched_a3,
        "dynamic_minus_matched_a3_validation": (
            deltas(valid_summary["dynamic"], matched_a3) if matched_a3 else None
        ),
        "paired_bootstrap_dynamic_vs_fixed": paired_bootstrap(valid_rows, fixed_valid_rows),
        "readiness": readiness,
        "folds": fold_meta,
    }
    write_json(artifact_dir / "selection_summary.json", summary)
    write_json(artifact_dir / "train_oof_margin_leaderboard.json", leaderboard)
    write_json(artifact_dir / "validation_selected_records.json", valid_rows)
    save_models(
        artifact_dir / "value_models.json",
        {**{f"P::{key}": value for key, value in p_models.items()}, **{f"A::{key}": value for key, value in a_models.items()}},
        metadata={"fixed_pair": list(fixed_pair), "p_margin": p_margin, "a_margin": a_margin},
    )
    print(json.dumps({
        "fixed_pair": list(fixed_pair),
        "selected_margins": summary["selected_margins"],
        "train_oof_ready": readiness["train_oof_ready"],
        "validation_ready": readiness["validation_ready"],
        "dynamic_action_variation_observed": readiness["dynamic_action_variation_observed_on_validation"],
        "effective_contextual_dynamic_game_confirmed": readiness["effective_contextual_dynamic_game_confirmed"],
        "causal_funnel": funnel,
    }, indent=2))
    print(f"Saved {artifact_dir / 'selection_summary.json'}")


if __name__ == "__main__":
    main()
