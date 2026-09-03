"""Locate the V8.2 bottleneck without generating, training, or tuning.

The audit separates five stages:

1. the unchanged Proposer report;
2. a gold-dependent editability oracle (diagnostic only);
3. the existing A proposal applied directly, bypassing the verifier;
4. the existing A proposal after the existing verifier;
5. the existing Router-selected validation records, when available.

Gold information is used only in this offline diagnosis.  No object produced by
this module is a deployable policy.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from game_theory_experiments_v2.metrics import evidence_prf_best_set, fever_correct
from game_theory_experiments_v5_full.metrics import macro_f1
from game_theory_experiments_v8_evidence_game.runtime import load_jsonl, write_json

from . import SCHEMA_VERSION


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "game_theory_experiments_v8_2_dynamic"
TASK_KEYS = (
    "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
    "evidence_f1", "fever_joint",
)


def _finite(value: float) -> float:
    value = float(value)
    return 0.0 if math.isnan(value) else value


def _clean_split(records, excluded_keys=()):
    """Keep one index per normalised claim and optionally remove cross-split keys."""
    excluded = set(excluded_keys)
    first = {}
    for row in sorted(records, key=lambda value: int(value["index"])):
        key = row["claim_key"]
        if key not in excluded:
            first.setdefault(key, int(row["index"]))
    return [
        row for row in records
        if first.get(row["claim_key"]) == int(row["index"])
    ]


def _groups(records):
    grouped = defaultdict(dict)
    for row in records:
        grouped[int(row["index"])][row["a_action"]] = row
    if not grouped:
        raise RuntimeError("No complete game records were found")
    expected = set(next(iter(grouped.values())))
    for index, cells in grouped.items():
        if set(cells) != expected:
            raise RuntimeError(
                f"Claim {index} has actions {sorted(cells)}, expected {sorted(expected)}"
            )
    if "A-ACCEPT" not in expected:
        raise RuntimeError("Every claim must contain the A-ACCEPT control")
    return dict(grouped)


def _evidence_result(row, label, evidence, source, action):
    evidence = sorted(set(int(value) for value in evidence))
    gold_sets = [set(values) for values in row["gold_evidence_sets"]]
    precision, recall, f1 = evidence_prf_best_set(evidence, gold_sets)
    fever = fever_correct(label, int(row["true_label"]), evidence, gold_sets)
    return {
        "index": int(row["index"]),
        "claim_key": row["claim_key"],
        "true_label": int(row["true_label"]),
        "label": int(label),
        "evidence": evidence,
        "evidence_precision": _finite(precision),
        "evidence_recall": _finite(recall),
        "evidence_f1": _finite(f1),
        "fever_ok": bool(fever),
        "source": source,
        "action": action,
    }


def proposer_result(row):
    p = row["proposer"]
    return _evidence_result(row, p.get("label", -1), p.get("evidence", []), "P", "A-ACCEPT")


def judged_result(row):
    final = row["outcome"]["final"]
    return _evidence_result(
        row, final.get("label", -1), final.get("evidence", []),
        row["outcome"]["events"].get("source", "P"), row["a_action"],
    )


def direct_result(row):
    """Apply a valid existing A proposal without asking the existing verifier."""
    base = proposer_result(row)
    action = row["a_action"]
    a = row["adversary"]
    if action == "A-ACCEPT" or not a.get("protocol_valid"):
        return base
    decision = str(a.get("audit_decision", "")).upper()
    if decision != "PROPOSE":
        return base
    label = base["label"]
    evidence = set(base["evidence"])
    if action == "A-LABEL" and a.get("label") in {0, 1, 2}:
        label = int(a["label"])
    elif action == "A-COMPLETE":
        evidence |= set(a.get("add_evidence", []))
    elif action == "A-PRUNE":
        evidence -= set(a.get("remove_evidence", []))
    else:
        return base
    return _evidence_result(row, label, evidence, "A-DIRECT", action)


def _objective(result, mode):
    compactness = -len(result["evidence"])
    if mode == "fever_first":
        return (
            int(result["fever_ok"]), result["evidence_f1"],
            result["evidence_precision"], result["evidence_recall"], compactness,
        )
    if mode == "f1_first":
        return (
            result["evidence_f1"], int(result["fever_ok"]),
            result["evidence_precision"], result["evidence_recall"], compactness,
        )
    raise KeyError(mode)


def _best(results, mode):
    return max(results, key=lambda result: _objective(result, mode))


def gold_edit_oracle(row, max_edits, mode):
    """Enumerate the V8.2 add-only/prune-only action space using hidden gold."""
    base = proposer_result(row)
    visible = set(int(value) for value in row["visible_evidence_indices"])
    chosen = set(base["evidence"])
    candidates = [base]

    addable = sorted(visible - chosen)
    removable = sorted(chosen)
    for size in range(1, min(max_edits, len(addable)) + 1):
        for edit in combinations(addable, size):
            result = _evidence_result(
                row, base["label"], chosen | set(edit), "GOLD-ADD", "A-COMPLETE",
            )
            result["edit_indices"] = list(edit)
            candidates.append(result)
    for size in range(1, min(max_edits, max(0, len(removable) - 1)) + 1):
        for edit in combinations(removable, size):
            result = _evidence_result(
                row, base["label"], chosen - set(edit), "GOLD-REMOVE", "A-PRUNE",
            )
            result["edit_indices"] = list(edit)
            candidates.append(result)
    return _best(candidates, mode)


def aggregate(results):
    if not results:
        return {key: 0.0 for key in TASK_KEYS} | {"n": 0}
    gold = [row["true_label"] for row in results]
    predicted = [row["label"] for row in results]
    mean = lambda key: sum(float(row[key]) for row in results) / len(results)
    return {
        "n": len(results),
        "accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(results),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": mean("evidence_precision"),
        "evidence_recall": mean("evidence_recall"),
        "evidence_f1": mean("evidence_f1"),
        "fever_joint": sum(bool(row["fever_ok"]) for row in results) / len(results),
        "action_counts": dict(Counter(row["action"] for row in results)),
        "source_counts": dict(Counter(row["source"] for row in results)),
    }


def _delta(left, right):
    return {key: float(left[key]) - float(right[key]) for key in TASK_KEYS}


def _task_relation(candidate, base):
    candidate_pair = (int(candidate["fever_ok"]), candidate["evidence_f1"])
    base_pair = (int(base["fever_ok"]), base["evidence_f1"])
    if candidate_pair > base_pair:
        return "beneficial"
    if candidate_pair < base_pair:
        return "harmful"
    return "unchanged"


def invalid_reason(row):
    """Return the first concrete V8.2 protocol failure, for diagnosis only."""
    action = row["a_action"]
    a = row["adversary"]
    if action in {"A-ACCEPT", "A-LABEL"} or a.get("protocol_valid"):
        return "valid_or_not_generated"
    decision = str(a.get("simple_decision", "UNKNOWN")).upper()
    indices = set(a.get("support_evidence", []))
    visible = set(row["visible_evidence_indices"])
    p_evidence = set(row["proposer"].get("evidence", []))
    if decision not in {"PASS", "ADD", "REMOVE"}:
        return "unparsed_decision"
    if indices - visible:
        return "invisible_indices"
    if decision == "PASS" and indices:
        return "pass_with_indices"
    if action == "A-COMPLETE":
        if decision == "PASS":
            return "other_invalid_pass"
        if decision != "ADD":
            return "wrong_operation"
        if not indices:
            return "empty_add"
        if len(indices) > 3:
            return "too_many_indices"
        if indices <= p_evidence:
            return "only_already_cited_indices"
    if action == "A-PRUNE":
        if decision == "PASS":
            return "other_invalid_pass"
        if decision != "REMOVE":
            return "wrong_operation"
        if not indices:
            return "empty_remove"
        if len(indices) > 3:
            return "too_many_indices"
        if not indices <= p_evidence:
            return "remove_indices_not_cited_by_P"
        if not p_evidence - indices:
            return "would_remove_all_P_evidence"
    return "other_protocol_failure"


def action_funnel(groups):
    output = {}
    actions = sorted(next(iter(groups.values())))
    for action in actions:
        rows = [cells[action] for cells in groups.values()]
        counts = Counter()
        direct_relations = Counter()
        judged_relations = Counter()
        f1_direct = f1_judged = fever_direct = fever_judged = 0.0
        for row in rows:
            a = row["adversary"]
            j = row.get("arbiter")
            base = proposer_result(row)
            direct = direct_result(row)
            judged = judged_result(row)
            counts["parsed"] += bool(a.get("parsed_ok"))
            counts["protocol_valid"] += bool(a.get("protocol_valid"))
            counts["proposed"] += a.get("audit_decision") == "PROPOSE"
            counts["verifier_called"] += j is not None
            counts["verifier_parsed"] += bool((j or {}).get("parsed_ok"))
            counts["verifier_supported"] += (j or {}).get("proposal_supported") == "YES"
            counts["verifier_necessary"] += (j or {}).get("proposal_necessary") == "YES"
            counts["accepted"] += bool((j or {}).get("accepted"))
            direct_relations[_task_relation(direct, base)] += 1
            judged_relations[_task_relation(judged, base)] += 1
            f1_direct += direct["evidence_f1"] - base["evidence_f1"]
            f1_judged += judged["evidence_f1"] - base["evidence_f1"]
            fever_direct += int(direct["fever_ok"]) - int(base["fever_ok"])
            fever_judged += int(judged["fever_ok"]) - int(base["fever_ok"])
            if _task_relation(direct, base) == "beneficial" and _task_relation(judged, base) != "beneficial":
                counts["beneficial_direct_edit_lost_after_verifier"] += 1
            if _task_relation(direct, base) == "harmful" and bool((j or {}).get("accepted")):
                counts["harmful_direct_edit_accepted"] += 1
            if bool((j or {}).get("accepted")) and _task_relation(judged, base) == "unchanged":
                counts["accepted_but_task_unchanged"] += 1
        n = len(rows)
        output[action] = {
            "n": n,
            **{key: int(value) for key, value in counts.items()},
            "protocol_invalid_reasons": dict(Counter(
                invalid_reason(row) for row in rows
                if row["a_action"] not in {"A-ACCEPT", "A-LABEL"}
                and not row["adversary"].get("protocol_valid")
            )),
            "direct_task_relation": dict(direct_relations),
            "judged_task_relation": dict(judged_relations),
            "mean_direct_evidence_f1_delta": f1_direct / n,
            "mean_judged_evidence_f1_delta": f1_judged / n,
            "mean_direct_fever_delta": fever_direct / n,
            "mean_judged_fever_delta": fever_judged / n,
        }
    return output


def _router_results(path, valid_keys):
    path = Path(path)
    if not path.exists():
        return None
    rows = load_jsonl(path) if path.suffix == ".jsonl" else json.loads(path.read_text())
    rows = [row for row in rows if row.get("claim_key") in valid_keys]
    if not rows:
        return None
    return [judged_result(row) for row in rows]


def audit_split(groups, max_edits, router_results=None):
    base = [proposer_result(cells["A-ACCEPT"]) for cells in groups.values()]
    gold_f1 = [gold_edit_oracle(cells["A-ACCEPT"], max_edits, "f1_first") for cells in groups.values()]
    gold_fever = [gold_edit_oracle(cells["A-ACCEPT"], max_edits, "fever_first") for cells in groups.values()]
    direct_f1 = [
        _best([direct_result(row) for row in cells.values()], "f1_first")
        for cells in groups.values()
    ]
    direct_fever = [
        _best([direct_result(row) for row in cells.values()], "fever_first")
        for cells in groups.values()
    ]
    judged_f1 = [
        _best([judged_result(row) for row in cells.values()], "f1_first")
        for cells in groups.values()
    ]
    judged_fever = [
        _best([judged_result(row) for row in cells.values()], "fever_first")
        for cells in groups.values()
    ]
    stages = {
        "p_only": aggregate(base),
        "gold_action_space_f1_oracle": aggregate(gold_f1),
        "gold_action_space_fever_oracle": aggregate(gold_fever),
        "generated_direct_f1_oracle": aggregate(direct_f1),
        "generated_direct_fever_oracle": aggregate(direct_fever),
        "generated_judged_f1_oracle": aggregate(judged_f1),
        "generated_judged_fever_oracle": aggregate(judged_fever),
        "router_selected": aggregate(router_results) if router_results else None,
    }
    p_only = stages["p_only"]
    deltas = {
        name: _delta(metrics, p_only)
        for name, metrics in stages.items()
        if metrics is not None and name != "p_only"
    }
    return {
        "stages": stages,
        "minus_p_only": deltas,
        "claim_opportunity": {
            "gold_f1_beneficial_claims": sum(_task_relation(a, b) == "beneficial" for a, b in zip(gold_f1, base)),
            "gold_fever_beneficial_claims": sum(_task_relation(a, b) == "beneficial" for a, b in zip(gold_fever, base)),
            "generated_direct_f1_beneficial_claims": sum(_task_relation(a, b) == "beneficial" for a, b in zip(direct_f1, base)),
            "generated_judged_f1_beneficial_claims": sum(_task_relation(a, b) == "beneficial" for a, b in zip(judged_f1, base)),
            "n": len(base),
        },
        "action_funnel": action_funnel(groups),
    }


def historical_dynamic(path):
    path = Path(path)
    if not path.exists():
        return None
    source = json.loads(path.read_text(encoding="utf-8"))
    return {
        "selected_dynamic": source["selected_game"],
        "matched_utility_fixed": source["matched_utility_fixed_game"],
        "matched_performance_fixed": source["matched_performance_fixed_reference"],
        "strongest_p_only": source["strongest_single_source_baseline"],
        "paired_bootstrap_vs_utility_fixed": source["dynamic_vs_utility_fixed_paired_bootstrap"],
        "paired_bootstrap_vs_performance_fixed": source["dynamic_vs_performance_fixed_paired_bootstrap"],
        "report_diversity": source["train_strategy_report_diversity"],
    }


def diagnose(valid_audit):
    """Issue only conclusions logically supported by the staged audit."""
    stages = valid_audit["stages"]
    base = stages["p_only"]
    gold = stages["gold_action_space_f1_oracle"]
    direct = stages["generated_direct_f1_oracle"]
    judged = stages["generated_judged_f1_oracle"]
    router = stages["router_selected"]
    eps = 1e-12
    action_space_gain = gold["evidence_f1"] - base["evidence_f1"]
    generation_gain = direct["evidence_f1"] - base["evidence_f1"]
    verifier_gain = judged["evidence_f1"] - base["evidence_f1"]
    router_gain = None if router is None else router["evidence_f1"] - base["evidence_f1"]
    if action_space_gain <= eps:
        bottleneck = "action_space_or_metric_alignment"
    elif generation_gain <= max(eps, 0.10 * action_space_gain):
        bottleneck = "A_candidate_generation"
    elif verifier_gain <= max(eps, 0.50 * generation_gain):
        bottleneck = "edit_verifier"
    elif router_gain is not None and router_gain <= max(eps, 0.50 * verifier_gain):
        bottleneck = "router_selection"
    else:
        bottleneck = "no_single_dominant_bottleneck"
    return {
        "primary_bottleneck_by_f1_funnel": bottleneck,
        "evidence_f1_gains_over_p_only": {
            "gold_action_space": action_space_gain,
            "generated_direct": generation_gain,
            "after_verifier": verifier_gain,
            "router": router_gain,
        },
        "interpretation_rule": (
            "Gold oracle tests editability; direct oracle tests A generation; "
            "judged oracle tests verifier retention; Router tests selection."
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(DEFAULT_SOURCE / "rollouts" / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(DEFAULT_SOURCE / "rollouts" / "valid_game.jsonl"))
    parser.add_argument(
        "--router-selected",
        default=str(DEFAULT_SOURCE / "artifacts" / "validation_selected_records.json"),
    )
    parser.add_argument(
        "--historical-dynamic",
        default=str(ROOT / "game_theory_experiments_v5_1b_offline" / "artifacts" / "selection_summary.json"),
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "artifacts" / "causal_audit.json"),
    )
    parser.add_argument("--max-edits", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_edits < 1:
        raise ValueError("--max-edits must be positive")
    raw_train = load_jsonl(args.train)
    raw_valid = load_jsonl(args.valid)
    valid = _clean_split(raw_valid)
    valid_keys = {row["claim_key"] for row in valid}
    train = _clean_split(raw_train, valid_keys)
    train_groups = _groups(train)
    valid_groups = _groups(valid)
    router = _router_results(args.router_selected, valid_keys)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "diagnostic_only": True,
        "gold_used_only_for_offline_counterfactuals": True,
        "no_model_calls": True,
        "no_training": True,
        "clean_train_claims": len(train_groups),
        "clean_valid_claims": len(valid_groups),
        "max_add_or_remove_indices": args.max_edits,
        "historical_dynamic_context": historical_dynamic(args.historical_dynamic),
        "train": audit_split(train_groups, args.max_edits),
        "validation": audit_split(valid_groups, args.max_edits, router),
    }
    summary["diagnosis"] = diagnose(summary["validation"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, summary)
    print(json.dumps(summary["diagnosis"], indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

