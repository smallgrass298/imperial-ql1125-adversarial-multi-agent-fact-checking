"""Offline one-factor sensitivity analysis for the final contextual PAJ game.

The analysis uses train and validation matrices prepared with the
multi-reference evidence protocol.
For every setting, action-value models and decision margins are fitted with
grouped train OOF predictions.  The resulting policy is then frozen and
evaluated on validation.  Validation is never used to choose a setting.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parent.parent
LEGACY_CODE = ROOT / "GT all experiment"
if str(LEGACY_CODE) not in sys.path:
    sys.path.insert(0, str(LEGACY_CODE))

from game_theory_experiments_v15_final_dynamic_paj.analyze import (  # noqa: E402
    A_ACTIONS,
    A_ACTIVE_MARGINS,
    EPS,
    MIN_ACTION_SHARE,
    P_ACTIONS,
    P_SWITCH_MARGINS,
    TASK_KEYS,
    best_fixed,
    deltas,
    deploy_from_predictions,
    evaluate,
    fit_value_models,
    group_cells,
    oof_predictions,
    predict_claim,
)
from game_theory_experiments_v15_final_dynamic_paj.config import (  # noqa: E402
    JUDGE_MARGIN,
    MAX_TASK_LOSS,
    MIN_ACTIVE_OVERRIDE_PRECISION,
    OOF_FOLDS,
    PAYOFFS,
    LinearPayoffWeights,
)
from game_theory_experiments_v15_final_dynamic_paj.io_utils import load_jsonl  # noqa: E402
from game_theory_experiments_v15_final_dynamic_paj.payoff import (  # noqa: E402
    _tokens,
    direct_a_public,
    report_metrics,
    resolve_public,
    task_value,
)


DEFAULT_TRAIN = ROOT / "multi_reference_evaluation/work/v15/train_game.jsonl"
DEFAULT_VALID = ROOT / "multi_reference_evaluation/work/v15/valid_game.jsonl"
DEFAULT_JSON = ROOT / "final GT result/V15_OFFLINE_SENSITIVITY.json"
DEFAULT_CSV = ROOT / "final GT result/V15_OFFLINE_SENSITIVITY.csv"

JUDGE_MARGINS = (0.0, 0.10, 0.25, 0.40, 0.60)
HARM_PENALTIES = (0.0, 0.40, 0.80, 1.20, 1.60)
TASK_LOSS_LIMITS = (0.0, 0.005, 0.01, 0.02)
OVERRIDE_PRECISION_THRESHOLDS = (0.50, 0.65, 0.75, 0.85)


def _mean(values) -> float:
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def materialise_variant(
    cell: Mapping[str, Any],
    weights: LinearPayoffWeights,
    judge_margin: float,
) -> dict[str, Any]:
    """Attach outcomes and utilities for one declared sensitivity setting."""

    value = copy.deepcopy(dict(cell))
    targets = value.get("offline_targets")
    if not isinstance(targets, Mapping):
        raise ValueError("Expected a raw cell with offline_targets")

    public = resolve_public(value, margin=float(judge_margin))
    p_metrics = report_metrics(value["proposer"], targets)
    a_metrics = report_metrics(value["adversary"], targets)
    final_metrics = report_metrics(public, targets)
    direct_metrics = report_metrics(direct_a_public(value), targets)

    p_value = task_value(p_metrics, weights)
    final_value = task_value(final_metrics, weights)
    direct_value = task_value(direct_metrics, weights)
    contribution = final_value - p_value
    direct_contribution = direct_value - p_value
    harmful = contribution < -1.0e-12
    beneficial = contribution > 1.0e-12
    active = str(value["a_action"]) != "A-ACCEPT"
    proposed = bool(public["events"]["a_proposed_change"])
    p_tokens = _tokens(value["proposer"])
    a_tokens = _tokens(value.get("adversary"), value.get("judge"))
    total_tokens = p_tokens + a_tokens

    p_utility = (
        weights.p_own_label_correct * float(p_metrics["label_correct"])
        + weights.p_final_task_value * final_value
        - weights.p_correct_overturn_penalty
        * float(
            p_metrics["label_correct"]
            and public["winner"] == "A"
            and not final_metrics["label_correct"]
        )
        - weights.p_token_k_penalty * p_tokens / 1000.0
    )
    if active:
        a_utility = (
            weights.a_realised_contribution * contribution
            + weights.a_final_label_correct * float(final_metrics["label_correct"])
            - weights.a_harm_penalty * float(harmful)
            - weights.a_active_cost
            - weights.a_unproductive_active_penalty
            * float(not proposed or abs(contribution) <= 1.0e-12)
            - weights.a_token_k_penalty * a_tokens / 1000.0
        )
    else:
        a_utility = (
            weights.a_correct_accept * float(p_metrics["label_correct"])
            - weights.a_wrong_accept_penalty * float(not p_metrics["label_correct"])
        )
    shared = (
        weights.shared_label_correct * float(final_metrics["label_correct"])
        + weights.shared_evidence_f1 * float(final_metrics["evidence_f1"])
        + weights.shared_fever * float(final_metrics["fever_ok"])
        - weights.shared_token_k_penalty * total_tokens / 1000.0
    )

    public["events"].update(
        {
            "realised_benefit": beneficial,
            "realised_harm": harmful,
            "direct_candidate_benefit": direct_contribution > 1.0e-12,
            "direct_candidate_harm": direct_contribution < -1.0e-12,
            "beneficial_candidate_lost_by_judge": (
                direct_contribution > 1.0e-12 and contribution <= 1.0e-12
            ),
            "harmful_candidate_blocked_by_judge": (
                direct_contribution < -1.0e-12 and contribution >= -1.0e-12
            ),
        }
    )
    value.update(
        {
            "phase": "offline_materialised",
            "offline_gold": {
                "true_label": int(targets["true_label"]),
                "gold_evidence_sets": [
                    list(map(int, evidence_set))
                    for evidence_set in targets["gold_evidence_sets"]
                ],
            },
            "outcome": {
                "public": public,
                "final": final_metrics,
                "total_tokens": total_tokens,
            },
            "role_metrics": {
                "proposer": p_metrics,
                "adversary": a_metrics,
                "direct_adversary": direct_metrics,
            },
            "payoffs": {
                "proposer_utility": float(p_utility),
                "adversary_utility": float(a_utility),
                "shared_utility": float(shared),
                "joint_utility": float(p_utility + a_utility + shared),
                "features": {
                    "p_task_value": float(p_value),
                    "final_task_value": float(final_value),
                    "direct_a_task_value": float(direct_value),
                    "realised_contribution": float(contribution),
                    "direct_contribution": float(direct_contribution),
                    "active_a_cost": bool(active),
                },
                "weights": weights.to_dict(),
            },
        }
    )
    value.pop("offline_targets", None)
    return value


def _action_dynamic(metrics: Mapping[str, Any]) -> dict[str, bool]:
    n = max(1, int(metrics["n"]))
    p_shares = [metrics["p_action_counts"].get(action, 0) / n for action in P_ACTIONS]
    a_shares = [metrics["a_action_counts"].get(action, 0) / n for action in A_ACTIONS]
    return {
        "both_p_actions_used": sum(share >= MIN_ACTION_SHARE for share in p_shares) >= 2,
        "accept_and_active_a_used": (
            a_shares[A_ACTIONS.index("A-ACCEPT")] >= MIN_ACTION_SHARE
            and sum(a_shares[1:]) >= MIN_ACTION_SHARE
        ),
    }


def policy_summary(
    rows: Sequence[Mapping[str, Any]],
    fixed_rows: Sequence[Mapping[str, Any]],
    max_task_loss: float,
    min_override_precision: float,
) -> dict[str, Any]:
    dynamic = evaluate(rows)
    fixed = evaluate(fixed_rows)
    same_p = evaluate(rows, source="proposer")
    dynamic_flags = _action_dynamic(dynamic)
    safe = {
        f"{key}_vs_fixed_safe": dynamic[key] >= fixed[key] - max_task_loss - EPS
        for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
    }
    safe.update(
        {
            f"{key}_vs_same_p_safe": dynamic[key] >= same_p[key] - max_task_loss - EPS
            for key in ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
        }
    )
    effectiveness = {
        **dynamic_flags,
        "joint_utility_beats_fixed": (
            dynamic["mean_joint_utility"] > fixed["mean_joint_utility"] + EPS
        ),
        "at_least_one_task_metric_beats_fixed": any(
            dynamic[key] > fixed[key] + EPS for key in TASK_KEYS
        ),
        "override_precision_sufficient": (
            dynamic["behaviour"]["override_precision"] >= min_override_precision
            if dynamic["behaviour"]["override_rate"] > 0
            else False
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


def select_margins(
    grouped,
    predictions,
    fixed_pair: tuple[str, str],
    max_task_loss: float,
    min_override_precision: float,
):
    fixed_rows = [grouped[key][fixed_pair] for key in sorted(grouped)]
    candidates = []
    for p_margin, a_margin in itertools.product(P_SWITCH_MARGINS, A_ACTIVE_MARGINS):
        rows = deploy_from_predictions(
            grouped, predictions, fixed_pair, p_margin, a_margin
        )
        summary = policy_summary(
            rows, fixed_rows, max_task_loss, min_override_precision
        )
        candidates.append(
            {
                "p_switch_margin": p_margin,
                "a_active_margin": a_margin,
                "summary": summary,
            }
        )
    return max(
        candidates,
        key=lambda value: (
            int(value["summary"]["ready"]),
            int(value["summary"]["hard_safe"]),
            int(value["summary"]["genuinely_dynamic"]),
            value["summary"]["dynamic"]["mean_joint_utility"],
            value["summary"]["dynamic"]["macro_f1"],
            -value["p_switch_margin"],
            -value["a_active_margin"],
        ),
    )


def _selected_reference_rows(selected_rows, reference_grouped):
    return [
        reference_grouped[str(row["claim_key"])][
            (str(row["p_action"]), str(row["a_action"]))
        ]
        for row in selected_rows
    ]


def run_setting(
    train_raw,
    valid_raw,
    fixed_pair,
    *,
    factor: str,
    value: float,
) -> dict[str, Any]:
    judge_margin = float(value) if factor == "judge_margin" else float(JUDGE_MARGIN)
    harm_penalty = float(value) if factor == "harm_penalty" else float(PAYOFFS.a_harm_penalty)
    max_task_loss = float(value) if factor == "max_task_loss" else float(MAX_TASK_LOSS)
    min_override_precision = (
        float(value)
        if factor == "min_override_precision"
        else float(MIN_ACTIVE_OVERRIDE_PRECISION)
    )
    variant_weights = replace(PAYOFFS, a_harm_penalty=harm_penalty)

    train_variant = group_cells(
        [materialise_variant(row, variant_weights, judge_margin) for row in train_raw]
    )
    valid_variant = group_cells(
        [materialise_variant(row, variant_weights, judge_margin) for row in valid_raw]
    )
    oof, _ = oof_predictions(train_variant, OOF_FOLDS, 151)
    selected = select_margins(
        train_variant,
        oof,
        fixed_pair,
        max_task_loss,
        min_override_precision,
    )
    p_models, a_models = fit_value_models(train_variant)
    valid_predictions = {
        key: predict_claim(cells, p_models, a_models)
        for key, cells in valid_variant.items()
    }
    p_margin = float(selected["p_switch_margin"])
    a_margin = float(selected["a_active_margin"])
    selected_variant_rows = deploy_from_predictions(
        valid_variant, valid_predictions, fixed_pair, p_margin, a_margin
    )
    variant_fixed_rows = [valid_variant[key][fixed_pair] for key in sorted(valid_variant)]
    validation_gate = policy_summary(
        selected_variant_rows,
        variant_fixed_rows,
        max_task_loss,
        min_override_precision,
    )

    # Use the original declared utility weights for the reported comparison.
    reference_valid = group_cells(
        [materialise_variant(row, PAYOFFS, judge_margin) for row in valid_raw]
    )
    selected_reference_rows = _selected_reference_rows(
        selected_variant_rows, reference_valid
    )
    fixed_reference_rows = [reference_valid[key][fixed_pair] for key in sorted(reference_valid)]
    metrics = evaluate(selected_reference_rows)
    same_p = evaluate(selected_reference_rows, source="proposer")
    fixed = evaluate(fixed_reference_rows)
    behaviour = metrics["behaviour"]
    return {
        "factor": factor,
        "value": float(value),
        "settings": {
            "judge_margin": judge_margin,
            "harm_penalty": harm_penalty,
            "max_task_loss": max_task_loss,
            "min_override_precision": min_override_precision,
        },
        "train_oof": {
            "selected_p_margin": p_margin,
            "selected_a_margin": a_margin,
            "ready": bool(selected["summary"]["ready"]),
            "hard_safe": bool(selected["summary"]["hard_safe"]),
            "genuinely_dynamic": bool(selected["summary"]["genuinely_dynamic"]),
        },
        "validation": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "evidence_f1": metrics["evidence_f1"],
            "fever_joint": metrics["fever_joint"],
            "mean_joint_utility_under_reference_weights": metrics["mean_joint_utility"],
            "active_strategy_rate": behaviour["active_strategy_rate"],
            "override_rate": behaviour["override_rate"],
            "beneficial_overrides": behaviour["beneficial_override_count"],
            "harmful_overrides": behaviour["harmful_override_count"],
            "override_precision": behaviour["override_precision"],
            "p_action_counts": metrics["p_action_counts"],
            "a_action_counts": metrics["a_action_counts"],
            "delta_vs_same_p": deltas(metrics, same_p),
            "delta_vs_fixed": deltas(metrics, fixed),
            "ready_under_variant_gate": bool(validation_gate["ready"]),
            "hard_safe_under_variant_gate": bool(validation_gate["hard_safe"]),
            "genuinely_dynamic": bool(validation_gate["genuinely_dynamic"]),
        },
    }


def _csv_rows(results):
    rows = []
    for result in results:
        validation = result["validation"]
        rows.append(
            {
                "factor": result["factor"],
                "value": result["value"],
                "p_margin": result["train_oof"]["selected_p_margin"],
                "a_margin": result["train_oof"]["selected_a_margin"],
                "train_oof_ready": result["train_oof"]["ready"],
                "accuracy": validation["accuracy"],
                "macro_f1": validation["macro_f1"],
                "evidence_f1": validation["evidence_f1"],
                "fever_joint": validation["fever_joint"],
                "reference_joint_utility": validation[
                    "mean_joint_utility_under_reference_weights"
                ],
                "active_strategy_rate": validation["active_strategy_rate"],
                "override_rate": validation["override_rate"],
                "beneficial_overrides": validation["beneficial_overrides"],
                "harmful_overrides": validation["harmful_overrides"],
                "override_precision": validation["override_precision"],
                "validation_ready": validation["ready_under_variant_gate"],
            }
        )
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--valid", default=str(DEFAULT_VALID))
    parser.add_argument("--output", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_raw = load_jsonl(args.train)
    valid_raw = load_jsonl(args.valid)
    base_train = group_cells(
        [materialise_variant(row, PAYOFFS, JUDGE_MARGIN) for row in train_raw]
    )
    fixed_pair, _ = best_fixed(base_train)
    sweeps = {
        "judge_margin": JUDGE_MARGINS,
        "harm_penalty": HARM_PENALTIES,
        "max_task_loss": TASK_LOSS_LIMITS,
        "min_override_precision": OVERRIDE_PRECISION_THRESHOLDS,
    }
    results = []
    for factor, values in sweeps.items():
        for value in values:
            results.append(
                run_setting(
                    train_raw,
                    valid_raw,
                    fixed_pair,
                    factor=factor,
                    value=value,
                )
            )

    output = {
        "schema_version": "v15-offline-one-factor-sensitivity-1",
        "design": {
            "selection": "grouped train OOF only; each selected policy is frozen before validation",
            "validation_role": "evaluation only",
            "one_factor_at_a_time": True,
            "reference_settings": {
                "judge_margin": float(JUDGE_MARGIN),
                "harm_penalty": float(PAYOFFS.a_harm_penalty),
                "max_task_loss": float(MAX_TASK_LOSS),
                "min_override_precision": float(MIN_ACTIVE_OVERRIDE_PRECISION),
            },
            "fixed_reference_pair": list(fixed_pair),
            "reported_joint_utility": "always calculated with the original reference weights",
            "llm_calls": 0,
            "test_claims_used": 0,
        },
        "results": results,
        "conclusion": {
            "validation_ready_settings": sum(
                result["validation"]["ready_under_variant_gate"] for result in results
            ),
            "total_settings": len(results),
            "all_factors_show_a_ready_setting": all(
                any(
                    result["factor"] == factor
                    and result["validation"]["ready_under_variant_gate"]
                    for result in results
                )
                for factor in sweeps
            ),
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    csv_rows = _csv_rows(results)
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(json.dumps(output["conclusion"], indent=2))
    print(f"Saved {output_path}")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
