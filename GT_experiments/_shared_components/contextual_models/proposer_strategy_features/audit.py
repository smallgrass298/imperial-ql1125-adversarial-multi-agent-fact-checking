"""Audit whether dynamic P has real, learnable headroom before reopening it.

Only the P reports from V7 are reused.  V7 A and Judge outputs are ignored.
Gold labels/evidence are used to build training targets and diagnostic oracles,
never as Router inputs.  Test labels are never loaded.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from game_theory_experiments_v2.metrics import evidence_prf_best_set, fever_correct
from game_theory_experiments_v5_full.metrics import macro_f1
from game_theory_experiments_v6_1.learning import ActionValueModel, fit_action_value_cv
from game_theory_experiments_v7.collect_game import claim_key
from game_theory_experiments_v7.features import CLAIM_FEATURE_NAMES, claim_features

from . import SCHEMA_VERSION
from .config import (
    ALPHAS,
    ARTIFACT_DIR,
    FOLDS,
    MAX_OOF_ACCURACY_LOSS,
    MAX_OOF_EVIDENCE_F1_LOSS,
    MAX_OOF_FEVER_LOSS,
    MAX_VALID_ACCURACY_LOSS,
    MAX_VALID_EVIDENCE_F1_LOSS,
    MAX_VALID_FEVER_LOSS,
    MIN_ACTION_SHARE,
    MIN_PAIR_ORACLE_UTILITY_GAIN,
    P_ACTIONS,
    PAYOFF_PROFILES,
    SOURCE,
    TEST_TSV,
)


TASK_KEYS = (
    "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
    "evidence_f1", "fever_joint",
)


def _finite(value):
    value = float(value)
    return 0.0 if math.isnan(value) else value


def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def load_split(source, split):
    source = Path(source)
    merged = source / f"{split}_game.jsonl"
    paths = [merged] if merged.exists() else sorted(source.glob(f"{split}_shard*-of-*.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"No V7 {split} rollout found under {source}. Expected {merged.name} "
            "or merged shard files."
        )
    rows = []
    seen = set()
    for path in paths:
        for row in load_jsonl(path):
            identity = row.get("rollout_id") or (
                row.get("split"), int(row["index"]), row["p_action"], row["a_action"]
            )
            identity = str(identity)
            if identity not in seen:
                rows.append(row)
                seen.add(identity)
    return rows, [str(path) for path in paths]


def test_keys(path):
    # Deliberately reads only statement text.  Test labels/evidence are unused.
    with Path(path).open("r", encoding="utf-8") as handle:
        return {
            claim_key(str(row.get("statement", "")))
            for row in csv.DictReader(handle, delimiter="\t")
            if str(row.get("statement", "")).strip()
        }


def clean_split(records, excluded=()):
    excluded = set(excluded)
    first = {}
    for row in sorted(records, key=lambda item: int(item["index"])):
        key = row.get("claim_key") or claim_key(row["statement"])
        row["claim_key"] = key
        if key not in excluded:
            first.setdefault(key, int(row["index"]))
    return [
        row for row in records
        if first.get(row["claim_key"]) == int(row["index"])
    ]


def p_groups(records):
    """Keep one P report per claim/action and ignore all old A/J outputs."""
    groups = defaultdict(dict)
    for row in records:
        if row.get("a_action") != "A-ACCEPT":
            continue
        groups[int(row["index"])][row["p_action"]] = row
    if not groups:
        raise RuntimeError("No V7 A-ACCEPT control rows were found")
    expected = set(P_ACTIONS)
    for index, cells in groups.items():
        if set(cells) != expected:
            raise RuntimeError(
                f"Claim {index} has P strategies {sorted(cells)}, expected {sorted(expected)}"
            )
    return dict(groups)


def p_result(row):
    proposer = row["proposer"]
    label = int(proposer.get("label", -1))
    evidence = sorted(set(int(value) for value in proposer.get("evidence", [])))
    gold_sets = [set(values) for values in row["gold_evidence_sets"]]
    precision, recall, f1 = evidence_prf_best_set(evidence, gold_sets)
    visible = set(int(value) for value in row["visible_evidence_indices"])
    invalid_rate = len(set(evidence) - visible) / len(evidence) if evidence else 0.0
    return {
        "index": int(row["index"]),
        "claim_key": row["claim_key"],
        "true_label": int(row["true_label"]),
        "label": label,
        "evidence": evidence,
        "evidence_precision": _finite(precision),
        "evidence_recall": _finite(recall),
        "evidence_f1": _finite(f1),
        "fever_ok": bool(fever_correct(label, int(row["true_label"]), evidence, gold_sets)),
        "invalid_citation_rate": invalid_rate,
        "p_action": row["p_action"],
    }


def utility(result, weights):
    return (
        weights["label_correct"] * float(result["label"] == result["true_label"])
        + weights["evidence_precision"] * result["evidence_precision"]
        + weights["evidence_recall"] * result["evidence_recall"]
        + weights["fever_joint"] * float(result["fever_ok"])
        + weights["invalid_citation_rate"] * result["invalid_citation_rate"]
    )


def aggregate(results, weights=None):
    if not results:
        return {"n": 0, **{key: 0.0 for key in TASK_KEYS}}
    gold = [row["true_label"] for row in results]
    predicted = [row["label"] for row in results]
    value = {
        "n": len(results),
        "accuracy": sum(g == p for g, p in zip(gold, predicted)) / len(results),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": sum(row["evidence_precision"] for row in results) / len(results),
        "evidence_recall": sum(row["evidence_recall"] for row in results) / len(results),
        "evidence_f1": sum(row["evidence_f1"] for row in results) / len(results),
        "fever_joint": sum(row["fever_ok"] for row in results) / len(results),
        "p_action_counts": dict(Counter(row["p_action"] for row in results)),
    }
    if weights is not None:
        value["mean_linear_utility"] = sum(utility(row, weights) for row in results) / len(results)
    return value


def view_audit(groups):
    coverages = []
    kinds = Counter()
    for cells in groups.values():
        for row in cells.values():
            view = row.get("p_view", {})
            pool_size = int(view.get("pool_size", 0))
            coverage = len(set(view.get("indices", []))) / pool_size if pool_size else 0.0
            coverages.append(coverage)
            kinds[str(view.get("kind", "missing"))] += 1
    return {
        "reports": len(coverages),
        "minimum_pool_coverage": min(coverages) if coverages else 0.0,
        "mean_pool_coverage": sum(coverages) / len(coverages) if coverages else 0.0,
        "view_kinds": dict(kinds),
        "complete_nonleaking_pool_confirmed": bool(coverages) and min(coverages) >= 1.0 - 1e-12,
    }


def fixed_action(train_groups, actions, weights):
    means = {
        action: sum(utility(p_result(cells[action]), weights) for cells in train_groups.values()) / len(train_groups)
        for action in actions
    }
    action = max(sorted(actions), key=lambda key: means[key])
    return action, means


def select_rows(groups, chooser):
    output, traces = [], []
    for index, cells in sorted(groups.items()):
        action, detail = chooser(index, cells)
        result = p_result(cells[action])
        output.append(result)
        traces.append({"index": index, "p_action": action, **detail})
    return output, traces


def oracle(groups, actions, weights):
    return select_rows(
        groups,
        lambda _index, cells: (
            max(sorted(actions), key=lambda action: utility(p_result(cells[action]), weights)),
            {"diagnostic_gold_oracle": True},
        ),
    )


def pair_diagnostics(train_groups, valid_groups, weights):
    output = []
    for pair in combinations(P_ACTIONS, 2):
        fixed, train_means = fixed_action(train_groups, pair, weights)
        train_fixed = [p_result(cells[fixed]) for cells in train_groups.values()]
        train_oracle, train_traces = oracle(train_groups, pair, weights)
        valid_fixed = [p_result(cells[fixed]) for cells in valid_groups.values()]
        valid_oracle, valid_traces = oracle(valid_groups, pair, weights)
        train_fixed_u = aggregate(train_fixed, weights)["mean_linear_utility"]
        train_oracle_u = aggregate(train_oracle, weights)["mean_linear_utility"]
        valid_fixed_u = aggregate(valid_fixed, weights)["mean_linear_utility"]
        valid_oracle_u = aggregate(valid_oracle, weights)["mean_linear_utility"]
        output.append({
            "pair": list(pair),
            "train_selected_fixed": fixed,
            "train_action_mean_utility": train_means,
            "train_oracle_action_counts": dict(Counter(row["p_action"] for row in train_traces)),
            "train_oracle_utility_gain_over_fixed": train_oracle_u - train_fixed_u,
            "validation_fixed": aggregate(valid_fixed, weights),
            "validation_oracle": aggregate(valid_oracle, weights),
            "validation_oracle_action_counts": dict(Counter(row["p_action"] for row in valid_traces)),
            "validation_oracle_utility_gain_over_fixed": valid_oracle_u - valid_fixed_u,
        })
    return sorted(
        output,
        key=lambda row: (
            row["train_oracle_utility_gain_over_fixed"],
            row["validation_oracle_utility_gain_over_fixed"],
        ),
        reverse=True,
    )


def feature_for(row):
    return claim_features(row["statement"], row["numbered_ruling"], row["p_view"])


def router_examples(groups, actions, weights):
    rows = []
    for index, cells in groups.items():
        features = feature_for(next(iter(cells.values())))
        for action in actions:
            rows.append({
                "features": features,
                "action": action,
                "target": utility(p_result(cells[action]), weights),
                "weight": 1.0,
                "group": index,
            })
    return rows


def oof_predictions(examples, actions, alpha, folds=FOLDS):
    group_ids = sorted({int(row["group"]) for row in examples})
    folds = min(folds, len(group_ids))
    output = {}
    for fold in range(folds):
        train = [row for row in examples if int(row["group"]) % folds != fold]
        held_groups = [group for group in group_ids if group % folds == fold]
        model = ActionValueModel(actions, CLAIM_FEATURE_NAMES, alpha).fit(train)
        for group in held_groups:
            features = next(row["features"] for row in examples if int(row["group"]) == group)
            output[group] = model.predict(features)
    return output


def router_select(groups, predictions):
    return select_rows(
        groups,
        lambda index, _cells: (
            max(sorted(predictions[index]), key=lambda action: predictions[index][action]),
            {"predicted_values": predictions[index], "gold_free_router_input": True},
        ),
    )


def metric_delta(left, right):
    return {key: left[key] - right[key] for key in (*TASK_KEYS, "mean_linear_utility")}


def action_dynamic(counts, n):
    return len(counts) >= 2 and all(value / n >= MIN_ACTION_SHARE for value in counts.values())


def fit_pair_router(train_groups, valid_groups, pair, weights):
    pair = tuple(pair)
    fixed, train_means = fixed_action(train_groups, pair, weights)
    examples = router_examples(train_groups, pair, weights)
    model = fit_action_value_cv(examples, pair, CLAIM_FEATURE_NAMES, ALPHAS, folds=FOLDS)
    oof = oof_predictions(examples, pair, model.alpha)
    oof_rows, oof_traces = router_select(train_groups, oof)
    train_fixed_rows = [p_result(cells[fixed]) for cells in train_groups.values()]
    train_fixed_metrics = aggregate(train_fixed_rows, weights)
    oof_metrics = aggregate(oof_rows, weights)
    valid_predictions = {
        index: model.predict(feature_for(next(iter(cells.values()))))
        for index, cells in valid_groups.items()
    }
    valid_rows, valid_traces = router_select(valid_groups, valid_predictions)
    valid_fixed_rows = [p_result(cells[fixed]) for cells in valid_groups.values()]
    valid_fixed_metrics = aggregate(valid_fixed_rows, weights)
    valid_metrics = aggregate(valid_rows, weights)
    oof_counts = Counter(row["p_action"] for row in oof_traces)
    valid_counts = Counter(row["p_action"] for row in valid_traces)
    checks = {
        "oof_utility_beats_fixed": oof_metrics["mean_linear_utility"] > train_fixed_metrics["mean_linear_utility"] + 1e-12,
        "oof_accuracy_safe": oof_metrics["accuracy"] >= train_fixed_metrics["accuracy"] - MAX_OOF_ACCURACY_LOSS,
        "oof_evidence_f1_safe": oof_metrics["evidence_f1"] >= train_fixed_metrics["evidence_f1"] - MAX_OOF_EVIDENCE_F1_LOSS,
        "oof_fever_safe": oof_metrics["fever_joint"] >= train_fixed_metrics["fever_joint"] - MAX_OOF_FEVER_LOSS,
        "oof_uses_both_actions": action_dynamic(oof_counts, len(oof_rows)),
        "validation_utility_beats_fixed": valid_metrics["mean_linear_utility"] > valid_fixed_metrics["mean_linear_utility"] + 1e-12,
        "validation_accuracy_safe": valid_metrics["accuracy"] >= valid_fixed_metrics["accuracy"] - MAX_VALID_ACCURACY_LOSS,
        "validation_evidence_f1_safe": valid_metrics["evidence_f1"] >= valid_fixed_metrics["evidence_f1"] - MAX_VALID_EVIDENCE_F1_LOSS,
        "validation_fever_safe": valid_metrics["fever_joint"] >= valid_fixed_metrics["fever_joint"] - MAX_VALID_FEVER_LOSS,
        "validation_uses_both_actions": action_dynamic(valid_counts, len(valid_rows)),
    }
    return {
        "pair": list(pair),
        "train_selected_fixed": fixed,
        "train_action_mean_utility": train_means,
        "model": model.to_dict(),
        "train_oof_fixed": train_fixed_metrics,
        "train_oof_dynamic": oof_metrics,
        "train_oof_dynamic_minus_fixed": metric_delta(oof_metrics, train_fixed_metrics),
        "train_oof_action_counts": dict(oof_counts),
        "validation_fixed": valid_fixed_metrics,
        "validation_dynamic": valid_metrics,
        "validation_dynamic_minus_fixed": metric_delta(valid_metrics, valid_fixed_metrics),
        "validation_action_counts": dict(valid_counts),
        "safety_checks": checks,
        "safe_router_exists": all(checks.values()),
        "validation_traces": valid_traces,
    }


def strategy_disagreement(groups):
    label_disagreements = evidence_disagreements = 0
    total_pairs = 0
    exclusive_label_correct = Counter()
    for cells in groups.values():
        for left, right in combinations(P_ACTIONS, 2):
            a, b = p_result(cells[left]), p_result(cells[right])
            total_pairs += 1
            label_disagreements += a["label"] != b["label"]
            evidence_disagreements += set(a["evidence"]) != set(b["evidence"])
            if (a["label"] == a["true_label"]) != (b["label"] == b["true_label"]):
                winner = left if a["label"] == a["true_label"] else right
                exclusive_label_correct[winner] += 1
    return {
        "strategy_pairs_compared": total_pairs,
        "label_disagreement_rate": label_disagreements / total_pairs if total_pairs else 0.0,
        "evidence_set_disagreement_rate": evidence_disagreements / total_pairs if total_pairs else 0.0,
        "exclusive_label_correct_counts": dict(exclusive_label_correct),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--test-tsv", default=str(TEST_TSV))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    raw_train, train_sources = load_split(args.source, "train")
    raw_valid, valid_sources = load_split(args.source, "valid")
    held_test_keys = test_keys(args.test_tsv)
    valid = clean_split(raw_valid, held_test_keys)
    valid_keys = {row["claim_key"] for row in valid}
    train = clean_split(raw_train, held_test_keys | valid_keys)
    train_groups, valid_groups = p_groups(train), p_groups(valid)
    train_view, valid_view = view_audit(train_groups), view_audit(valid_groups)
    input_comparable = (
        train_view["complete_nonleaking_pool_confirmed"]
        and valid_view["complete_nonleaking_pool_confirmed"]
    )

    fixed_metrics = {}
    sensitivity = {}
    for profile, weights in PAYOFF_PROFILES.items():
        fixed, means = fixed_action(train_groups, P_ACTIONS, weights)
        fixed_metrics[profile] = {
            "train_selected_action": fixed,
            "train_action_mean_utility": means,
            "validation": aggregate(
                [p_result(cells[fixed]) for cells in valid_groups.values()], weights,
            ),
        }
        sensitivity[profile] = pair_diagnostics(train_groups, valid_groups, weights)

    reference_pairs = sensitivity["reference"]
    best_pair = reference_pairs[0]
    pair_headroom = (
        best_pair["train_oracle_utility_gain_over_fixed"] >= MIN_PAIR_ORACLE_UTILITY_GAIN
        and best_pair["validation_oracle_utility_gain_over_fixed"] >= MIN_PAIR_ORACLE_UTILITY_GAIN
    )
    robust_pair = all(
        set(sensitivity[profile][0]["pair"]) == set(best_pair["pair"])
        for profile in PAYOFF_PROFILES
    )
    router = fit_pair_router(
        train_groups, valid_groups, best_pair["pair"], PAYOFF_PROFILES["reference"],
    )
    ready = bool(input_comparable and pair_headroom and robust_pair and router["safe_router_exists"])

    summary = {
        "schema_version": SCHEMA_VERSION,
        "purpose": "Decide whether two P strategies should be reopened before rebuilding the full P/A game.",
        "diagnostic_only": True,
        "test_has_not_been_run": True,
        "test_labels_or_evidence_loaded": False,
        "old_v7_a_and_j_outputs_used": False,
        "old_v7_p_reports_used": True,
        "split_audit": {
            "source_train_files": train_sources,
            "source_valid_files": valid_sources,
            "raw_train_claims": len({int(row["index"]) for row in raw_train}),
            "clean_train_claims": len(train_groups),
            "raw_valid_claims": len({int(row["index"]) for row in raw_valid}),
            "clean_valid_claims": len(valid_groups),
            "test_claim_keys_read_without_labels": len(held_test_keys),
            "excluded_train_test_overlap_claims": len({row["claim_key"] for row in raw_train} & held_test_keys),
            "excluded_valid_test_overlap_claims": len({row["claim_key"] for row in raw_valid} & held_test_keys),
        },
        "input_view_audit": {"train": train_view, "validation": valid_view, "comparable": input_comparable},
        "linear_payoff_profiles": PAYOFF_PROFILES,
        "fixed_p_results": fixed_metrics,
        "strategy_disagreement": {
            "train": strategy_disagreement(train_groups),
            "validation": strategy_disagreement(valid_groups),
        },
        "pair_oracle_sensitivity": sensitivity,
        "selected_candidate_pair": best_pair["pair"],
        "candidate_pair_headroom_gate": pair_headroom,
        "candidate_pair_robust_across_payoff_profiles": robust_pair,
        "two_p_router": {key: value for key, value in router.items() if key not in {"model", "validation_traces"}},
        "readiness_checks": {
            "saved_inputs_confirm_complete_pool": input_comparable,
            "pair_has_train_and_validation_oracle_headroom": pair_headroom,
            "pair_is_robust_across_payoff_profiles": robust_pair,
            "claim_only_router_passes_oof_and_validation": router["safe_router_exists"],
        },
        "ready_to_reopen_two_p_in_full_game": ready,
        "next_step_if_ready": "Apply the two-P Router before P generation, then train A on outcomes from both P strategies.",
        "next_step_if_not_ready": "Keep P-FALSIFY fixed and improve A; do not call the system a bilateral dynamic game.",
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "two_p_claim_only_router_candidate",
        "candidate_actions": best_pair["pair"],
        "router_inputs": list(CLAIM_FEATURE_NAMES),
        "gold_available_to_router": False,
        "model": router["model"],
        "deploy_in_full_game": ready,
        "readiness_checks": summary["readiness_checks"],
        "train_claim_keys": sorted({row["claim_key"] for row in train}),
        "valid_claim_keys": sorted(valid_keys),
        "test_claim_keys_excluded": sorted(held_test_keys),
    }
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "router_candidate.json", policy)
    write_json(artifact / "validation_router_traces.json", router["validation_traces"])
    print(json.dumps(summary, indent=2))
    print(f"READY_TO_REOPEN_TWO_P_IN_FULL_GAME={ready}")


if __name__ == "__main__":
    main()
