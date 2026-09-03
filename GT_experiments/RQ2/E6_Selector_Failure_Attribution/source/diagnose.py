"""Diagnose generation, Judge ranking, and selector-routing bottlenecks."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from game_theory_experiments_v15_final_dynamic_paj.io_utils import load_jsonl, write_json
from game_theory_experiments_v15_1_hetero_selector.config import FOLDS, SEED
from game_theory_experiments_v15_1_hetero_selector.selector import (
    EPS,
    Context,
    _bootstrap_claim_delta,
    _same_p_rows,
    build_contexts,
    evaluate,
    nested_grouped_oof,
)


PACKAGE = Path(__file__).resolve().parent
ARTIFACT_DIR = PACKAGE / "artifacts"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    base = "game_theory_experiments_v15_final_dynamic_paj"
    parser.add_argument("--homogeneous", default=f"{base}/rollouts/valid_game.jsonl")
    parser.add_argument(
        "--heterogeneous", default=f"{base}/heterogeneity/valid_different_a_model.jsonl"
    )
    parser.add_argument("--output", default=str(ARTIFACT_DIR / "diagnosis.json"))
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def _mean(values):
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _judge_gap(candidate) -> float | None:
    judge = candidate.row.get("judge") or {}
    if not judge.get("parsed_ok"):
        return None
    try:
        p_score = float(judge.get("p_linear_score"))
        a_score = float(judge.get("a_linear_score"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(p_score) or not math.isfinite(a_score):
        return None
    return a_score - p_score


def _auc(positive_scores, negative_scores):
    pairs = len(positive_scores) * len(negative_scores)
    if not pairs:
        return None
    credit = 0.0
    for positive in positive_scores:
        for negative in negative_scores:
            credit += float(positive > negative) + 0.5 * float(positive == negative)
    return credit / pairs


def _pearson(left, right):
    if len(left) < 2 or len(left) != len(right):
        return None
    lm, rm = _mean(left), _mean(right)
    numerator = sum((x - lm) * (y - rm) for x, y in zip(left, right))
    lss = sum((x - lm) ** 2 for x in left)
    rss = sum((y - rm) ** 2 for y in right)
    return numerator / math.sqrt(lss * rss) if lss > 0.0 and rss > 0.0 else None


def candidate_quality(contexts: Sequence[Context]):
    grouped = defaultdict(list)
    for context in contexts:
        for candidate in context.candidates:
            grouped[candidate.identity].append(candidate)
    result = {}
    for identity, candidates in sorted(grouped.items()):
        valid = [candidate for candidate in candidates if candidate.valid_change]
        result[identity] = {
            "candidates": len(candidates),
            "valid_changes": len(valid),
            "beneficial": sum(candidate.contribution > EPS for candidate in valid),
            "harmful": sum(candidate.contribution < -EPS for candidate in valid),
            "unchanged": sum(abs(candidate.contribution) <= EPS for candidate in valid),
            "benefit_rate_among_valid": _mean(candidate.contribution > EPS for candidate in valid),
            "harm_rate_among_valid": _mean(candidate.contribution < -EPS for candidate in valid),
            "mean_contribution": _mean(candidate.contribution for candidate in valid),
            "judge_selected_a_rate": _mean(
                (candidate.row.get("judge") or {}).get("selected_side") == "A"
                for candidate in valid
            ),
        }
    return result


def judge_diagnostics(contexts: Sequence[Context]):
    candidates = [
        candidate
        for context in contexts
        for candidate in context.candidates
        if candidate.valid_change and _judge_gap(candidate) is not None
    ]
    positive = [_judge_gap(candidate) for candidate in candidates if candidate.contribution > EPS]
    nonpositive = [_judge_gap(candidate) for candidate in candidates if candidate.contribution <= EPS]
    harmful = [_judge_gap(candidate) for candidate in candidates if candidate.contribution < -EPS]
    safe = [_judge_gap(candidate) for candidate in candidates if candidate.contribution >= -EPS]
    gaps = [_judge_gap(candidate) for candidate in candidates]
    contributions = [candidate.contribution for candidate in candidates]
    judge_accepts = [
        candidate for candidate in candidates
        if (candidate.row.get("judge") or {}).get("selected_side") == "A" and _judge_gap(candidate) > 0.0
    ]
    return {
        "scored_valid_candidates": len(candidates),
        "benefit_auc_from_judge_gap": _auc(positive, nonpositive),
        "harm_avoidance_auc_from_judge_gap": _auc(safe, harmful),
        "judge_gap_contribution_pearson": _pearson(gaps, contributions),
        "mean_gap": {
            "beneficial": _mean(positive),
            "nonpositive": _mean(nonpositive),
            "harmful": _mean(harmful),
        },
        "judge_would_accept": len(judge_accepts),
        "accepted_beneficial": sum(candidate.contribution > EPS for candidate in judge_accepts),
        "accepted_harmful": sum(candidate.contribution < -EPS for candidate in judge_accepts),
        "accepted_unchanged": sum(abs(candidate.contribution) <= EPS for candidate in judge_accepts),
        "accepted_benefit_precision": _mean(
            candidate.contribution > EPS for candidate in judge_accepts
        ),
    }


def _oracle(context):
    values = [candidate for candidate in context.candidates if candidate.valid_change]
    candidate = max(values, key=lambda value: (value.contribution, value.identity), default=None)
    return candidate if candidate is not None and candidate.contribution > EPS else None


def selector_funnel(contexts: Sequence[Context], selected_rows: Sequence[Mapping]):
    context_by_id = {context.context_id: context for context in contexts}
    selected_by_id = {
        f"{row['claim_key']}|{row['p_action']}": row for row in selected_rows
    }
    counts = Counter()
    positive_oracle_gain = 0.0
    selected_positive_gain = 0.0
    selected_net_gain = 0.0
    oracle_sources = Counter()
    selected_sources_on_opportunity = Counter()
    for context_id, context in context_by_id.items():
        row = selected_by_id[context_id]
        oracle = _oracle(context)
        switched = row["source"] != "P"
        selected_gain = float(row["contribution"])
        selected_net_gain += selected_gain
        if oracle is None:
            counts["no_oracle_opportunity"] += 1
            if switched and selected_gain < -EPS:
                counts["harmful_switch_without_opportunity"] += 1
            elif switched:
                counts["unnecessary_switch_without_opportunity"] += 1
            continue
        counts["oracle_opportunity"] += 1
        positive_oracle_gain += oracle.contribution
        oracle_sources[oracle.identity] += 1
        if not switched:
            counts["missed_by_accept"] += 1
            continue
        selected_sources_on_opportunity[row["candidate_identity"]] += 1
        if selected_gain > EPS:
            counts["beneficial_candidate_selected"] += 1
            selected_positive_gain += selected_gain
            if row["candidate_identity"] == oracle.identity:
                counts["exact_oracle_candidate_selected"] += 1
            else:
                counts["beneficial_but_suboptimal_candidate"] += 1
        elif selected_gain < -EPS:
            counts["harmful_candidate_selected_despite_opportunity"] += 1
        else:
            counts["unchanged_candidate_selected_despite_opportunity"] += 1
    opportunity = counts["oracle_opportunity"]
    return {
        "counts": dict(counts),
        "opportunity_detection_recall": (
            counts["beneficial_candidate_selected"] / opportunity if opportunity else 0.0
        ),
        "exact_oracle_recall": (
            counts["exact_oracle_candidate_selected"] / opportunity if opportunity else 0.0
        ),
        "positive_oracle_gain_captured": (
            selected_positive_gain / positive_oracle_gain if positive_oracle_gain else None
        ),
        "net_oracle_gain_captured": (
            selected_net_gain / positive_oracle_gain if positive_oracle_gain else None
        ),
        "oracle_best_candidate_counts": dict(oracle_sources),
        "selected_candidate_counts_on_opportunities": dict(selected_sources_on_opportunity),
    }


def _filtered_contexts(contexts: Sequence[Context], predicate):
    return [
        Context(
            claim_key=context.claim_key,
            p_action=context.p_action,
            p_row=context.p_row,
            p_task_value=context.p_task_value,
            candidates=[candidate for candidate in context.candidates if predicate(candidate)],
        )
        for context in contexts
    ]


def oof_ablation(contexts: Sequence[Context], folds: int, seed: int):
    definitions = {
        "all_candidates": lambda candidate: True,
        "llama_only": lambda candidate: candidate.model_name == "LLAMA_A",
        "qwen_only": lambda candidate: candidate.model_name == "QWEN_A",
        "label_only": lambda candidate: candidate.a_action == "A-LABEL-CHALLENGE",
        "evidence_only": lambda candidate: candidate.a_action == "A-EVIDENCE-CHALLENGE",
    }
    result, selected = {}, {}
    baseline = evaluate(_same_p_rows(contexts))
    for name, predicate in definitions.items():
        subset = _filtered_contexts(contexts, predicate)
        # Keep the exact same claim folds across all ablations.
        rows, fold_details, _ = nested_grouped_oof(subset, folds, seed)
        metrics = evaluate(rows)
        metrics["paired_claim_bootstrap"] = _bootstrap_claim_delta(rows, seed)
        metrics["accuracy_delta_from_same_p"] = metrics["accuracy"] - baseline["accuracy"]
        metrics["evidence_f1_delta_from_same_p"] = metrics["evidence_f1"] - baseline["evidence_f1"]
        metrics["fever_delta_from_same_p"] = metrics["fever_joint"] - baseline["fever_joint"]
        metrics["fold_thresholds"] = [
            {
                "fold": item["fold"],
                "benefit_margin": item["benefit_margin"],
                "harm_limit": item["harm_limit"],
            }
            for item in fold_details
        ]
        result[name] = metrics
        selected[name] = rows
    return baseline, result, selected


def run(homogeneous_raw, heterogeneous_raw, folds: int = FOLDS, seed: int = SEED):
    contexts, models = build_contexts(homogeneous_raw, heterogeneous_raw)
    baseline, ablations, selected = oof_ablation(contexts, folds, seed)
    full_rows = selected["all_candidates"]
    diagnosis = {
        "schema_version": "v15.2-selector-failure-attribution-1",
        "diagnostic_only": True,
        "test_set_used": False,
        "gold_free_oof_deployment": True,
        "claims": len({context.claim_key for context in contexts}),
        "claim_p_contexts": len(contexts),
        "models": models,
        "same_p": baseline,
        "candidate_quality_by_model_action": candidate_quality(contexts),
        "judge_diagnostics": judge_diagnostics(contexts),
        "selector_funnel": selector_funnel(contexts, full_rows),
        "nested_grouped_oof_ablations": ablations,
        "interpretation_guide": {
            "candidate_generation": "Oracle opportunities and candidate benefit/harm by model/action.",
            "judge_ranking": "AUC=0.5 means Judge gap is no better than chance for ranking benefit.",
            "selector_detection": "Missed-by-accept means a useful candidate existed but no switch was made.",
            "selector_choice": "Harmful/suboptimal selection means a switch was made to the wrong candidate.",
            "ablations": "These identify whether one action/model is more learnable; they do not tune a test policy.",
        },
    }
    return diagnosis


def main():
    args = parse_args()
    homogeneous = load_jsonl(args.homogeneous)
    heterogeneous = load_jsonl(args.heterogeneous)
    if not homogeneous or not heterogeneous:
        raise SystemExit("Missing V15 homogeneous or heterogeneous validation rollout.")
    result = run(homogeneous, heterogeneous, args.folds, args.seed)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
