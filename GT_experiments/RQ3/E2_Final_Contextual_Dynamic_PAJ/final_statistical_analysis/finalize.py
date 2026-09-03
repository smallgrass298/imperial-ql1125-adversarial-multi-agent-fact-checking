"""Create the final audit, metrics registry, game table, and failure funnel."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from game_theory_experiments_v5_full.metrics import macro_f1
from game_theory_experiments_v15_final_dynamic_paj.analyze import (
    aggregate_game_diagnostic,
    best_fixed,
    contextual_regret_diagnostic,
    deploy_from_predictions,
    evaluate,
    fit_value_models,
    group_cells,
    matched_a3_metrics,
    predict_claim,
)
from game_theory_experiments_v15_final_dynamic_paj.config import A_ACTIONS, P_ACTIONS
from game_theory_experiments_v15_final_dynamic_paj.io_utils import load_jsonl, write_json
from game_theory_experiments_v15_final_dynamic_paj.payoff import final_report, report_metrics
from game_theory_experiments_v15_final_dynamic_paj.preflight import audit as preflight_audit

from .config import (
    ARTIFACTS,
    BOOTSTRAP_ITERATIONS,
    TABLES,
    V15,
    V151,
    V152,
    V153,
)


TASK_KEYS = ("accuracy", "macro_f1", "evidence_precision", "evidence_recall", "evidence_f1", "fever_joint")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v15", default=str(V15))
    parser.add_argument("--v151", default=str(V151))
    parser.add_argument("--v152", default=str(V152))
    parser.add_argument("--v153", default=str(V153))
    parser.add_argument("--artifacts", default=str(ARTIFACTS))
    parser.add_argument("--tables", default=str(TABLES))
    return parser.parse_args()


def _read(path: Path, required: bool = True):
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values):
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _hash_report(report: Mapping | None):
    report = report or {}
    raw = report.get("raw_output")
    payload = raw if raw not in (None, "") else (
        int(report.get("label", -1)),
        tuple(sorted(map(int, report.get("evidence", [])))),
        str(report.get("reason", "")),
    )
    return hashlib.sha256(repr(payload).encode()).hexdigest()


def _write_csv(path: Path, rows: Sequence[Mapping], fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fieldnames = list(fieldnames or (rows[0].keys() if rows else []))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def matrix_integrity(raw_rows: Sequence[Mapping], split: str):
    counts = Counter()
    p_hashes = defaultdict(set)
    exact_ids = set()
    duplicates = []
    for row in raw_rows:
        key = (str(row.get("claim_key")), str(row.get("p_action")), str(row.get("a_action")))
        if key in exact_ids:
            duplicates.append("|".join(key))
        exact_ids.add(key)
        counts[str(row.get("claim_key"))] += 1
        p_hashes[(str(row.get("claim_key")), str(row.get("p_action")))].add(
            _hash_report(row.get("proposer"))
        )
    expected_cells = len(P_ACTIONS) * len(A_ACTIONS)
    incomplete = {key: value for key, value in counts.items() if value != expected_cells}
    inconsistent_p = ["|".join(key) for key, hashes in p_hashes.items() if len(hashes) != 1]
    checks = {
        "nonempty": bool(raw_rows),
        "no_duplicate_cells": not duplicates,
        "complete_2x3_per_claim": not incomplete,
        "same_p_report_across_a_actions": not inconsistent_p,
    }
    return {
        "split": split,
        "rows": len(raw_rows),
        "claims": len(counts),
        "expected_cells_per_claim": expected_cells,
        "checks": checks,
        "duplicates": duplicates[:10],
        "incomplete_claims": dict(list(incomplete.items())[:10]),
        "inconsistent_p_contexts": inconsistent_p[:10],
        "passed": all(checks.values()),
    }


def heterogeneous_integrity(original, heterogeneous):
    left = {(str(r["claim_key"]), str(r["p_action"]), str(r["a_action"])): r for r in original}
    right = {(str(r["claim_key"]), str(r["p_action"]), str(r["a_action"])): r for r in heterogeneous}
    unmatched = sorted(set(right) - set(left))
    changed_p = ["|".join(key) for key in sorted(set(right) & set(left))
                 if _hash_report(right[key].get("proposer")) != _hash_report(left[key].get("proposer"))]
    changed_j = ["|".join(key) for key in sorted(set(right) & set(left))
                 if (right[key].get("models") or {}).get("J") != (left[key].get("models") or {}).get("J")]
    return {
        "heterogeneous_rows": len(heterogeneous),
        "matched_cells": len(set(right) & set(left)),
        "unmatched_cells": unmatched[:10],
        "changed_p_reports": changed_p[:10],
        "changed_j_models": changed_j[:10],
        "passed": bool(right) and not unmatched and not changed_p and not changed_j,
    }


def _reports_from_matched_a3(raw_rows):
    result = {}
    for row in raw_rows:
        key = str(row["claim_key"])
        if key in result:
            raise ValueError(f"duplicate matched A3 claim: {key}")
        result[key] = {
            "report": report_metrics(row["judge"], row["offline_targets"]),
            "true_label": int(row["offline_targets"]["true_label"]),
        }
    return result


def _row_report(row, source="final"):
    return final_report(row, source)


def _metric(report, gold, name):
    if name == "accuracy":
        return float(int(report.get("label", -1)) == int(gold))
    if name == "fever_joint":
        return float(bool(report.get("fever_ok", False)))
    return float(report.get(name, 0.0))


def _aggregate_metric(items, name):
    """Evaluate one metric on a resampled list of aligned report records."""
    if name == "macro_f1":
        gold = [int(item["true_label"]) for item in items]
        prediction = [int(item["report"].get("label", -1)) for item in items]
        return float(macro_f1(gold, prediction))
    return _mean(
        _metric(item["report"], item["true_label"], name)
        for item in items
    )


def paired_bootstrap_claim(candidate, reference, metrics=TASK_KEYS, iterations=BOOTSTRAP_ITERATIONS, seed=15091):
    """Paired claim-level bootstrap for aligned report dictionaries."""
    keys = sorted(set(candidate) & set(reference))
    if not keys or set(candidate) != set(reference):
        raise ValueError("paired inputs must have identical non-empty claim keys")
    rng = random.Random(seed)
    result = {}
    for metric in metrics:
        for key in keys:
            c, r = candidate[key], reference[key]
            if int(c["true_label"]) != int(r["true_label"]):
                raise ValueError(f"gold mismatch for {key}")
        candidate_items = [candidate[key] for key in keys]
        reference_items = [reference[key] for key in keys]
        observed = _aggregate_metric(candidate_items, metric) - _aggregate_metric(reference_items, metric)
        samples = []
        for _ in range(iterations):
            indices = [rng.randrange(len(keys)) for _ in keys]
            c_sample = [candidate_items[index] for index in indices]
            r_sample = [reference_items[index] for index in indices]
            samples.append(_aggregate_metric(c_sample, metric) - _aggregate_metric(r_sample, metric))
        samples.sort()
        result[metric] = {
            "observed_delta": observed,
            "bootstrap_95_ci": [
                samples[int(.025 * iterations)],
                samples[min(iterations - 1, int(.975 * iterations))],
            ],
            "probability_positive": _mean(value > 0 for value in samples),
            "two_sided_bootstrap_p": min(1.0, 2 * min(_mean(v >= 0 for v in samples), _mean(v <= 0 for v in samples))),
        }
    return {"n_claims": len(keys), "resampling_unit": "claim", "iterations": iterations, "metrics": result}


def _selected_dict(rows, source="final"):
    result = {}
    for row in rows:
        key = str(row["claim_key"])
        if key in result:
            raise ValueError(f"duplicate selected claim: {key}")
        result[key] = {
            "report": dict(_row_report(row, source)),
            "true_label": int(row["offline_gold"]["true_label"]),
        }
    return result


def historical_registry():
    """Frozen previously reported numbers with explicit non-causal scope."""
    return [
        {"experiment": "A3 topology baseline", "split": "historical 200-test", "n": 200,
         "accuracy": .8450, "macro_f1": .7070, "evidence_precision": None,
         "evidence_recall": None, "evidence_f1": .4858, "fever_joint": .5450,
         "scope": "background only", "source": "hpc_results_2026-07-23/multiagent/v5_summary.json"},
        {"experiment": "A3 paired regenerated", "split": "reused 200-test", "n": 200,
         "accuracy": .8250, "macro_f1": .6863, "evidence_precision": .3954,
         "evidence_recall": .7588, "evidence_f1": .4845, "fever_joint": .5450,
         "scope": "paired historical baseline", "source": "hpc_results_v2_full_2026-07-23/v2finaltest_test_summary_A3.json"},
        {"experiment": "V8.8 Same-P", "split": "reused 200-test diagnostic", "n": 200,
         "accuracy": .8100, "macro_f1": .6866196693, "evidence_precision": .3244385365,
         "evidence_recall": .8651760739, "evidence_f1": .4339165336, "fever_joint": .6800,
         "scope": "stagewise paired control", "source": "V8.8 paired analysis console/artifact"},
        {"experiment": "V8.8 dynamic evidence game", "split": "reused 200-test diagnostic", "n": 200,
         "accuracy": .8100, "macro_f1": .6866196693, "evidence_precision": .3268112083,
         "evidence_recall": .8721024809, "evidence_f1": .4423473225, "fever_joint": .6800,
         "scope": "diagnostic, not confirmatory", "source": "V8.8 paired analysis console/artifact"},
    ]


def _metrics_row(experiment, split, metrics, scope, source):
    return {
        "experiment": experiment,
        "split": split,
        "n": metrics.get("n"),
        **{key: metrics.get(key) for key in TASK_KEYS},
        "scope": scope,
        "source": source,
    }


def build_registry(v15_summary, v151, v153):
    rows = historical_registry()
    for name, metrics in (
        ("V15 Same-P", v15_summary["validation"]["same_p"]),
        ("V15 best fixed", v15_summary["validation"]["fixed"]),
        ("V15 contextual dynamic", v15_summary["validation"]["dynamic"]),
        ("V15 joint-utility Oracle", v15_summary["validation_oracle"]),
    ):
        rows.append(_metrics_row(name, "58-validation", metrics,
                                 "final framework validation" if "Oracle" not in name else "post-hoc upper bound",
                                 "V15 selection_summary.json"))
    if v15_summary.get("matched_a3_validation"):
        rows.append(_metrics_row("V15 Matched A3", "58-validation", v15_summary["matched_a3_validation"],
                                 "exact shared-P mechanism control", "V15 selection_summary.json"))
    for name, key, scope in (
        ("V15.1 Same-P", "same_p", "40-claim heterogeneous diagnostic"),
        ("V15.1 gold-free selector", "nested_grouped_oof_selector", "40-claim OOF diagnostic"),
        ("V15.1 union Oracle", "union_candidate_oracle", "40-claim post-hoc upper bound"),
    ):
        rows.append(_metrics_row(name, "40-validation claims / 80 P-contexts", v151["controls"][key], scope,
                                 "V15.1 selector_summary.json"))
    for name, key, scope in (
        ("V15.3 Same-P", None, "58-validation / 116 P-contexts"),
        ("V15.3 one-stage", "one_stage", "frozen two-stage diagnostic"),
        ("V15.3 two-stage", "two_stage", "frozen two-stage diagnostic"),
        ("V15.3 final Oracle", "final", "post-hoc upper bound after Judge"),
        ("V15.3 direct Oracle", "direct", "post-hoc upper bound before Judge"),
    ):
        if key is None:
            metrics = v153["same_p"]["validation"]
        elif key in ("one_stage", "two_stage"):
            metrics = v153[key]["validation"]
        elif key == "final":
            metrics = v153["oracles"]["validation_final_after_judge"]
        else:
            metrics = v153["oracles"]["validation_direct_before_judge"]
        rows.append(_metrics_row(name, "58-validation claims / 116 P-contexts", metrics, scope,
                                 "V15.3 summary.json"))
    return rows


def payoff_rows(game):
    rows = []
    for key, values in game["matrix"].items():
        p_action, a_action = key.split("|", 1)
        rows.append({"p_action": p_action, "a_action": a_action, **values})
    return rows


def failure_funnel(v152, v153):
    funnel = v152["selector_funnel"]["counts"]
    opportunity = int(funnel.get("oracle_opportunity", 0))
    beneficial_selected = int(funnel.get("beneficial_candidate_selected", 0))
    final_direct = int(v153["oracles"]["validation_direct_before_judge"]["active_candidates"])
    final_after = int(v153["oracles"]["validation_final_after_judge"]["active_candidates"])
    deployed_benefit = int(v153["two_stage"]["validation"]["beneficial"])
    return [
        {"stage": "Heterogeneous candidate opportunity (40-claim audit)", "count": opportunity,
         "denominator": v152["claim_p_contexts"], "source": "V15.2"},
        {"stage": "Gold-free selector chose a beneficial candidate", "count": beneficial_selected,
         "denominator": v152["claim_p_contexts"], "source": "V15.2"},
        {"stage": "Direct beneficial opportunity (58-claim full validation)", "count": final_direct,
         "denominator": v153["data"]["validation_contexts"], "source": "V15.3"},
        {"stage": "Opportunity retained after current Judge", "count": final_after,
         "denominator": v153["data"]["validation_contexts"], "source": "V15.3"},
        {"stage": "Two-stage deployed beneficial change", "count": deployed_benefit,
         "denominator": v153["data"]["validation_contexts"], "source": "V15.3"},
    ]


def write_markdown(path, audit, registry, payoff, stats, funnel, v15, v151, v152, v153):
    def percent(value):
        return "—" if value is None else f"{100*float(value):.2f}%"
    lines = [
        "# Final game-theory evidence package",
        "",
        "> Generated from the frozen experiment artifacts. Evaluation splits and Oracle diagnostics are reported separately.",
        "",
        "## 1. Data and implementation audit",
        "",
        f"- Overall audit passed: **{audit['passed']}**",
        f"- Clean split sizes: `{audit['preflight']['clean_split_sizes']}`",
        f"- Cross-split overlap: `{audit['preflight']['clean_overlap']}`",
        f"- Complete V15 train 2×3 matrix: **{audit['v15_train']['passed']}**",
        f"- Complete V15 validation 2×3 matrix: **{audit['v15_validation']['passed']}**",
        f"- Exact shared-P matched A3: **{audit['matched_a3']['passed']}**",
        f"- Heterogeneous-A control keeps P and J fixed: **{audit['heterogeneity']['passed']}**",
        "",
        "## 2. Consolidated results",
        "",
        "| Experiment | Split | N | Accuracy | Macro-F1 | Evidence-F1 | FEVER | Scope |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in registry:
        lines.append(
            f"| {row['experiment']} | {row['split']} | {row['n']} | {percent(row['accuracy'])} | "
            f"{percent(row['macro_f1'])} | {percent(row['evidence_f1'])} | "
            f"{percent(row['fever_joint'])} | {row['scope']} |"
        )
    lines += [
        "",
        "## 3. Restricted empirical sequential game",
        "",
        f"- Validation restricted Stackelberg benchmark: `{v15['restricted_aggregate_game']['validation']['restricted_aggregate_stackelberg_benchmark']}`",
        f"- Validation contextual regret: `{v15['validation_contextual_regret']}`",
        "- The table is an aggregate best-response diagnostic for the specified action space.",
        "",
        "## 4. Opportunity funnel",
        "",
        "| Stage | Count | Denominator | Source |",
        "|---|---:|---:|---|",
    ]
    for row in funnel:
        lines.append(f"| {row['stage']} | {row['count']} | {row['denominator']} | {row['source']} |")
    lines += [
        "",
        "## 5. Statistical results",
        "",
        "- V15 paired comparisons use a claim-level bootstrap; full results are in `artifacts/paired_statistics.json`.",
        f"- V15.1 gold-free selector mean gain: `{v151['controls']['nested_grouped_oof_selector']['mean_gain_over_same_p']:+.6f}`; "
        f"95% CI `{v151['selector_bootstrap']['bootstrap_95_ci']}`.",
        f"- V15.3 two-stage validation mean gain: `{v153['two_stage']['validation']['mean_gain_over_same_p']:+.6f}`; "
        f"95% CI `{v153['two_stage']['validation_bootstrap']['bootstrap_95_ci']}`.",
        "",
        "## 6. Main findings",
        "",
        "1. A and the heterogeneous model generate a small set of complementary candidates, giving the action space a positive Oracle upper bound.",
        "2. Beneficial challenges are sparse, while incorrect label challenges have particularly high cost.",
        f"3. The Judge benefit AUC is `{v152['judge_diagnostics']['benefit_auc_from_judge_gap']:.3f}`, indicating weak candidate discrimination.",
        "4. The gold-free selector captures few beneficial opportunities, so the safety gate tends towards Accept or a fixed action.",
        "5. The gap between the direct and post-J Oracles identifies arbitration as a separate source of information loss.",
        "6. The dynamic PAJ policy does not reliably outperform matched A3 and frequently approaches a restricted pure response.",
        "",
        "## 7. Reporting scope",
        "",
        "- The 200-claim study is reported as a diagnostic evaluation.",
        "- The 40-claim heterogeneity study measures model diversity and candidate opportunity.",
        "- The 58-claim validation split evaluates the frozen V15 framework.",
        "- Oracle results are reported as post-hoc upper bounds.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(v15_path=V15, v151_path=V151, v152_path=V152, v153_path=V153, artifacts=ARTIFACTS, tables=TABLES):
    v15_path, v151_path, v152_path, v153_path = map(Path, (v15_path, v151_path, v152_path, v153_path))
    artifacts, tables = Path(artifacts), Path(tables)
    artifacts.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    train_raw = load_jsonl(v15_path / "rollouts/train_game.jsonl")
    valid_raw = load_jsonl(v15_path / "rollouts/valid_game.jsonl")
    matched_raw = load_jsonl(v15_path / "matched_a3/valid_matched_a3.jsonl")
    hetero_raw = load_jsonl(v15_path / "heterogeneity/valid_different_a_model.jsonl")
    if not all((train_raw, valid_raw, matched_raw, hetero_raw)):
        raise FileNotFoundError("V15 train/valid/matched-A3/heterogeneous rollouts must all exist")

    train_grouped, valid_grouped = group_cells(train_raw), group_cells(valid_raw)
    if set(train_grouped) & set(valid_grouped):
        raise ValueError("V15 train/validation overlap")
    v15_summary = _read(v15_path / "artifacts/selection_summary.json")
    v151 = _read(v151_path / "artifacts/selector_summary.json")
    v152 = _read(v152_path / "artifacts/diagnosis.json")
    v153 = _read(v153_path / "artifacts/summary.json")

    matched_metrics = matched_a3_metrics(matched_raw, valid_grouped)
    audit = {
        "preflight": preflight_audit(),
        "v15_train": matrix_integrity(train_raw, "train"),
        "v15_validation": matrix_integrity(valid_raw, "validation"),
        "claim_overlap": sorted(set(train_grouped) & set(valid_grouped)),
        "matched_a3": {"passed": bool(matched_metrics and matched_metrics.get("exact_shared_p_verified")),
                       "metrics": matched_metrics},
        "heterogeneity": heterogeneous_integrity(valid_raw, hetero_raw),
    }
    audit["passed"] = bool(
        audit["preflight"]["ready_to_submit"]
        and audit["v15_train"]["passed"]
        and audit["v15_validation"]["passed"]
        and not audit["claim_overlap"]
        and audit["matched_a3"]["passed"]
        and audit["heterogeneity"]["passed"]
    )
    write_json(artifacts / "integrity_audit.json", audit)

    selected_rows = _read(v15_path / "artifacts/validation_selected_records.json")
    if not isinstance(selected_rows, list) or not selected_rows:
        raise ValueError("V15 validation_selected_records.json must contain a non-empty JSON list")
    fixed_pair = tuple(v15_summary["fixed_reference"]["pair"])
    fixed_rows = [valid_grouped[key][fixed_pair] for key in sorted(valid_grouped)]
    dynamic = _selected_dict(selected_rows)
    same_p = _selected_dict(selected_rows, source="proposer")
    fixed = _selected_dict(fixed_rows)
    matched = _reports_from_matched_a3(matched_raw)
    stats = {
        "dynamic_vs_same_p": paired_bootstrap_claim(dynamic, same_p),
        "dynamic_vs_fixed": paired_bootstrap_claim(dynamic, fixed, seed=15092),
        "dynamic_vs_matched_a3": paired_bootstrap_claim(dynamic, matched, seed=15093),
        "scope_warning": "All comparisons are paired within the 58-claim V15 validation split.",
    }
    write_json(artifacts / "paired_statistics.json", stats)

    registry = build_registry(v15_summary, v151, v153)
    _write_csv(tables / "master_results.csv", registry)
    write_json(artifacts / "master_results.json", registry)

    game = {
        "train": aggregate_game_diagnostic(train_grouped),
        "validation": aggregate_game_diagnostic(valid_grouped),
        "validation_contextual_regret": contextual_regret_diagnostic(selected_rows, valid_grouped),
    }
    write_json(artifacts / "empirical_game.json", game)
    payoff = payoff_rows(game["validation"])
    _write_csv(tables / "validation_payoff_matrix.csv", payoff)

    funnel = failure_funnel(v152, v153)
    _write_csv(tables / "failure_funnel.csv", funnel)
    write_json(artifacts / "failure_funnel.json", funnel)

    candidate_rows = [
        {"candidate": key, **values}
        for key, values in v152["candidate_quality_by_model_action"].items()
    ]
    _write_csv(tables / "candidate_quality.csv", candidate_rows)

    write_markdown(
        Path("GAME_THEORY_FINAL_EVIDENCE_CN.md"), audit, registry, payoff, stats, funnel,
        v15_summary, v151, v152, v153,
    )
    return {"audit": audit, "statistics": stats, "registry": registry, "game": game, "funnel": funnel}


def main():
    args = parse_args()
    result = run(args.v15, args.v151, args.v152, args.v153, args.artifacts, args.tables)
    print(json.dumps({
        "integrity_passed": result["audit"]["passed"],
        "result_rows": len(result["registry"]),
        "validation_stackelberg_benchmark": result["game"]["validation"]["restricted_aggregate_stackelberg_benchmark"],
        "failure_funnel": result["funnel"],
    }, indent=2))


if __name__ == "__main__":
    main()
