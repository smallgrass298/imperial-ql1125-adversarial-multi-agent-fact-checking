"""Fit and evaluate the frozen V13 confidence-bonded PAJ mechanism.

The module deliberately separates three phases:

1. clean-train grouped OOF calibration and margin selection;
2. one full-train refit of the confidence calibration;
3. frozen validation evaluation.

Validation is never consulted by a policy-selection function.  Gold labels are
used only after P/A/J generation, through :func:`payoffs.materialise`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from game_theory_experiments_v5_full.metrics import macro_f1

from . import SCHEMA_VERSION
from .confidence import (
    HIGH_BOND,
    LOW_BOND,
    apply_bond_policy,
    fit_bond_policy,
)
from .config import (
    ARTIFACT_DIR,
    JUDGE_MARGIN_GRID,
    MATCHED_A3_DIR,
    MAX_PARSE_FAILURE_RATE,
    MAX_TASK_LOSS,
    MIN_OVERRIDE_PRECISION,
    ROLLOUT_DIR,
)
from .metrics import TASK_KEYS, evaluate, mean, task_deltas
from .payoffs import materialise, role_metrics


PACKAGE = Path(__file__).resolve().parent
BONDS = ("HIGH-BOND", "LOW-BOND")
A_POLICIES = ("A-ACCEPT", "A-AUDIT")
DEFAULT_MARGINS = tuple(float(value) for value in JUDGE_MARGIN_GRID)
_EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument(
        "--matched-a3-train", default=str(MATCHED_A3_DIR / "train_matched_a3.jsonl")
    )
    parser.add_argument(
        "--matched-a3-valid", default=str(MATCHED_A3_DIR / "valid_matched_a3.jsonl")
    )
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--margins", type=float, nargs="+", default=DEFAULT_MARGINS)
    return parser.parse_args()


def load_jsonl(path: str | Path, *, optional: bool = False) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        if optional:
            return []
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _claim_key(row: Mapping[str, Any]) -> str:
    for key in ("claim_key", "example_id", "id", "index"):
        if key in row and str(row[key]) != "":
            return str(row[key])
    raise ValueError("Every row requires claim_key, example_id, id, or index")


def _canonical_bond(value: Any) -> str:
    if isinstance(value, Mapping):
        value = value.get("bond", value.get("action", value.get("strategy")))
    text = str(value or "").strip().upper().replace("_", "-")
    aliases = {
        "HIGH": "HIGH-BOND",
        "HIGH-BOND": "HIGH-BOND",
        "P-HIGH-BOND": "HIGH-BOND",
        "LOW": "LOW-BOND",
        "LOW-BOND": "LOW-BOND",
        "P-LOW-BOND": "LOW-BOND",
    }
    if text not in aliases:
        raise ValueError(f"Unknown bond {value!r}")
    return aliases[text]


def _row_bond(row: Mapping[str, Any]) -> str:
    return _canonical_bond(row.get("p_bond", row.get("bond")))


def _p_signature(row: Mapping[str, Any]) -> tuple[Any, ...]:
    proposer = row.get("proposer") or {}
    explicit = row.get("p_report_hash")
    if explicit:
        return ("hash", str(explicit))
    return (
        "content",
        proposer.get("label"),
        tuple(int(value) for value in proposer.get("evidence", [])),
        str(proposer.get("reason", "")),
    )


def group_cells(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Return one complete HIGH/LOW pair per claim and verify shared P reports."""

    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for original in rows:
        row = dict(original)
        key, bond = _claim_key(row), _row_bond(row)
        if bond in grouped[key]:
            raise ValueError(f"Duplicate {bond} cell for claim {key}")
        grouped[key][bond] = row
    if not grouped:
        raise ValueError("No game cells were supplied")
    expected = set(BONDS)
    for key, cells in grouped.items():
        if set(cells) != expected:
            raise ValueError(
                f"Claim {key} has bonds {sorted(cells)}, expected {sorted(expected)}"
            )
        signatures = {_p_signature(cell) for cell in cells.values()}
        if len(signatures) != 1:
            raise ValueError(f"HIGH/LOW cells for claim {key} do not share exactly one P")
    return dict(grouped)


def _confidence_scores(row: Mapping[str, Any]) -> list[float]:
    confidence = row.get("confidence")
    candidates: Sequence[Any] = (
        confidence if isinstance(confidence, Mapping) else {},
        row,
    )
    for source in candidates:
        for key in (
            "normalized_log_scores",
            "label_log_scores",
            "label_scores",
            "scores",
        ):
            if key not in source:
                continue
            values = source[key]
            if isinstance(values, Mapping):
                values = [
                    values.get(label, values.get(label.lower()))
                    for label in ("True", "Half-True", "False")
                ]
            result = [float(value) for value in values]
            if len(result) == 3 and all(math.isfinite(value) for value in result):
                return result
    raise ValueError(f"Claim {_claim_key(row)} does not contain three label scores")


def calibration_rows(game: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[dict]:
    """Deduplicate the two bond cells before confidence calibration."""

    output = []
    for key in sorted(game):
        row = game[key]["LOW-BOND"]
        proposer = row.get("proposer") or {}
        true_label = row.get("true_label", row.get("gold_label"))
        if true_label is None:
            raise ValueError(f"Claim {key} has no offline gold label")
        output.append(
            {
                "claim_key": key,
                "normalized_log_scores": _confidence_scores(row),
                "p_label": proposer.get("label", row.get("p_label")),
                "gold_label": true_label,
            }
        )
    return output


def _force_accept(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Create the declared A-ACCEPT counterfactual without touching P or gold."""

    row = copy.deepcopy(dict(raw))
    proposer = row["proposer"]
    adversary = dict(row.get("adversary") or {})
    adversary.update(
        {
            "parsed_ok": True,
            "protocol_valid": True,
            "action": "ACCEPT",
            "label": int(proposer["label"]),
            "evidence": list(proposer.get("evidence", [])),
            "reason": "A-ACCEPT counterfactual: retain the unchanged P report.",
        }
    )
    row["adversary"] = adversary
    # In the online protocol ACCEPT ends the dispute, so an always-accept
    # counterfactual must not retain a Judge call copied from an audit cell.
    row["judge"] = None
    row.pop("judges", None)
    return row


def _materialise_rows(raw_rows: Sequence[Mapping[str, Any]], margin: float) -> list[dict]:
    return [materialise(row, margin=float(margin)) for row in raw_rows]


def _accept_rows(raw_rows: Sequence[Mapping[str, Any]], margin: float) -> list[dict]:
    return [materialise(_force_accept(row), margin=float(margin)) for row in raw_rows]


def _task_safety(candidate: Mapping[str, Any], same_p: Mapping[str, Any]) -> tuple[dict, dict]:
    delta = task_deltas(candidate, same_p)
    checks = {
        "accuracy_safe": delta["accuracy"] >= -MAX_TASK_LOSS - _EPS,
        "macro_f1_safe": delta["macro_f1"] >= -MAX_TASK_LOSS - _EPS,
        "evidence_f1_safe": delta["evidence_f1"] >= -MAX_TASK_LOSS - _EPS,
        "fever_joint_safe": delta["fever_joint"] >= -MAX_TASK_LOSS - _EPS,
    }
    return delta, checks


def _summarise_policy_records(
    selected: Sequence[dict], accept: Sequence[dict]
) -> dict[str, Any]:
    game = evaluate(selected)
    same_p = evaluate(selected, source="proposer")
    accept_metrics = evaluate(accept)
    delta, checks = _task_safety(game, same_p)
    behaviour = game["behaviour"]
    checks.update(
        {
            "judge_parse_safe": behaviour["judge_parse_failure_rate"]
            <= MAX_PARSE_FAILURE_RATE + _EPS,
            "override_precision_safe": (
                behaviour["override_precision"] >= MIN_OVERRIDE_PRECISION - _EPS
                if behaviour["a_selection_rate"] > 0.0
                else True
            ),
        }
    )
    effectiveness = {
        "at_least_one_task_gain": max(
            delta["accuracy"],
            delta["macro_f1"],
            delta["evidence_f1"],
            delta["fever_joint"],
        )
        > _EPS,
        "adversarial_stage_active": behaviour["a_challenge_rate"] > 0.0,
        "at_least_one_override": behaviour["a_selection_rate"] > 0.0,
        "joint_utility_beats_accept_control": game["mean_joint_utility"]
        >= accept_metrics["mean_joint_utility"] - _EPS,
    }
    return {
        "same_p": same_p,
        "a_accept_control": accept_metrics,
        "game": game,
        "game_minus_same_p": delta,
        "hard_safety_checks": checks,
        "effectiveness_checks": effectiveness,
        "hard_safe": all(checks.values()),
        "effective": all(effectiveness.values()),
    }


def _strip_records(value: Mapping[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in {"records", "accept_records"}}


def _select_train_candidate(candidates: Sequence[Mapping[str, Any]]) -> tuple[dict, str]:
    """Safety has lexical priority; joint utility breaks ties among safe choices."""

    values = [dict(value) for value in candidates]
    if not values:
        raise ValueError("At least one train candidate is required")
    safe = [value for value in values if value["summary"]["hard_safe"]]
    if safe:
        selected = max(
            safe,
            key=lambda value: (
                value["summary"]["game"]["mean_joint_utility"],
                value["summary"]["game"]["evidence_f1"],
                float(value["margin"]),
            ),
        )
        return selected, "safe_train_candidate_maximising_joint_utility"
    selected = max(
        values,
        key=lambda value: (
            sum(value["summary"]["hard_safety_checks"].values()),
            value["summary"]["game"]["mean_joint_utility"],
            float(value["margin"]),
        ),
    )
    return selected, "no_safe_train_candidate_diagnostic_only"


def _oof_bond_decisions(policy: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    fallback = bool(policy.get("fallback_all_low"))
    decisions = {}
    for prediction in policy["oof_diagnostics"]["predictions"]:
        key = str(prediction["claim_key"])
        candidate = _canonical_bond(prediction["candidate_bond"])
        bond = "LOW-BOND" if fallback else candidate
        decisions[key] = {
            "q": float(prediction["q"]),
            "fold": int(prediction["fold"]),
            "candidate_bond": candidate,
            "bond": bond,
            "fallback_all_low_applied": fallback,
        }
    return decisions


def _apply_frozen_bond_policy(
    game: Mapping[str, Mapping[str, Mapping[str, Any]]], policy: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    decisions = {}
    for key in sorted(game):
        row = game[key]["LOW-BOND"]
        proposer = row.get("proposer") or {}
        value = apply_bond_policy(
            _confidence_scores(row), proposer.get("label", row.get("p_label")), policy
        )
        value = dict(value)
        value["bond"] = _canonical_bond(value["bond"])
        value["utility_maximising_bond"] = _canonical_bond(
            value["utility_maximising_bond"]
        )
        decisions[key] = value
    return decisions


def _raw_selected(
    game: Mapping[str, Mapping[str, Mapping[str, Any]]],
    decisions: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [game[key][_canonical_bond(decisions[key]["bond"])] for key in sorted(game)]


def _fixed_raw(
    game: Mapping[str, Mapping[str, Mapping[str, Any]]], bond: str
) -> list[dict[str, Any]]:
    bond = _canonical_bond(bond)
    return [game[key][bond] for key in sorted(game)]


def _screen_main_oof(
    game: Mapping[str, Mapping[str, Mapping[str, Any]]],
    bond_policy: Mapping[str, Any],
    margins: Sequence[float],
) -> tuple[dict, list[dict], dict[str, dict[str, Any]], str]:
    decisions = _oof_bond_decisions(bond_policy)
    raw = _raw_selected(game, decisions)
    candidates = []
    for margin in margins:
        records = _materialise_rows(raw, margin)
        accept = _accept_rows(raw, margin)
        candidates.append(
            {
                "margin": float(margin),
                "summary": _summarise_policy_records(records, accept),
                "records": records,
                "accept_records": accept,
            }
        )
    selected, status = _select_train_candidate(candidates)
    return selected, candidates, decisions, status


def _screen_fixed_backup(
    game: Mapping[str, Mapping[str, Mapping[str, Any]]], margins: Sequence[float]
) -> tuple[dict, list[dict], str]:
    candidates = []
    for bond in BONDS:
        raw = _fixed_raw(game, bond)
        for margin in margins:
            records = _materialise_rows(raw, margin)
            accept = _accept_rows(raw, margin)
            candidates.append(
                {
                    "bond": bond,
                    "margin": float(margin),
                    "summary": _summarise_policy_records(records, accept),
                    "records": records,
                    "accept_records": accept,
                }
            )
    selected, status = _select_train_candidate(candidates)
    return selected, candidates, status


def _matrix_cell(rows: Sequence[dict]) -> dict[str, Any]:
    metrics = evaluate(rows)
    return {
        "n": len(rows),
        "proposer_utility": metrics["mean_proposer_utility"],
        "adversary_utility": metrics["mean_adversary_utility"],
        "shared_utility": metrics["mean_shared_utility"],
        "joint_utility": metrics["mean_joint_utility"],
        "task_metrics": metrics,
    }


def empirical_payoff_matrix(
    game: Mapping[str, Mapping[str, Mapping[str, Any]]], margin: float
) -> dict[str, dict[str, Any]]:
    """Build the honest restricted 2x2 policy matrix.

    A-AUDIT is the report-conditioned policy that may emit ACCEPT or CHALLENGE;
    A-ACCEPT is its declared always-accept alternative.  The matrix therefore
    does not pretend that ungenerated natural-language challenges were observed.
    """

    matrix = {}
    for bond in BONDS:
        raw = _fixed_raw(game, bond)
        matrix[f"{bond}|A-AUDIT"] = _matrix_cell(_materialise_rows(raw, margin))
        matrix[f"{bond}|A-ACCEPT"] = _matrix_cell(_accept_rows(raw, margin))
    return matrix


def solve_restricted_sequential_game(matrix: Mapping[str, Mapping[str, Any]]) -> dict:
    a_best: dict[str, str] = {}
    for bond in BONDS:
        a_best[bond] = max(
            sorted(A_POLICIES),
            key=lambda action: matrix[f"{bond}|{action}"]["adversary_utility"],
        )
    p_bond = max(
        sorted(BONDS),
        key=lambda bond: matrix[f"{bond}|{a_best[bond]}"]["proposer_utility"],
    )
    a_policy = a_best[p_bond]
    cell = matrix[f"{p_bond}|{a_policy}"]
    return {
        "solution_concept": "restricted aggregate pure-strategy best-response diagnostic",
        "scope_note": (
            "This summarises only aggregate payoffs for the declared HIGH/LOW "
            "bond and A-ACCEPT/A-AUDIT policy sets. It is not an SPNE or Nash "
            "proof for the deployed claim-conditional language policies."
        ),
        "move_order": "P chooses bond -> A observes P report and bond -> A audit policy acts -> one anonymous J scores P/A",
        "a_best_response_after_each_bond": a_best,
        "p_bond": p_bond,
        "a_policy": a_policy,
        "cell": f"{p_bond}|{a_policy}",
        "p_regret": max(
            matrix[f"{bond}|{a_best[bond]}"]["proposer_utility"] for bond in BONDS
        )
        - cell["proposer_utility"],
        "a_regret": max(
            matrix[f"{p_bond}|{action}"]["adversary_utility"]
            for action in A_POLICIES
        )
        - cell["adversary_utility"],
    }


def contextual_regret(
    game: Mapping[str, Mapping[str, Mapping[str, Any]]],
    decisions: Mapping[str, Mapping[str, Any]],
    margin: float,
) -> dict[str, Any]:
    traces = []
    for key in sorted(game):
        cells: dict[tuple[str, str], dict] = {}
        for bond in BONDS:
            raw = game[key][bond]
            cells[(bond, "A-AUDIT")] = materialise(raw, margin)
            cells[(bond, "A-ACCEPT")] = materialise(_force_accept(raw), margin)
        chosen_bond = _canonical_bond(decisions[key]["bond"])
        chosen = cells[(chosen_bond, "A-AUDIT")]
        a_best_value = max(
            cells[(chosen_bond, action)]["payoffs"]["adversary_utility"]
            for action in A_POLICIES
        )
        induced = {}
        for bond in BONDS:
            a_best_action = max(
                sorted(A_POLICIES),
                key=lambda action: cells[(bond, action)]["payoffs"]["adversary_utility"],
            )
            induced[bond] = cells[(bond, a_best_action)]["payoffs"]["proposer_utility"]
        expected = decisions[key].get("expected_utilities", {})
        expected_selected = expected.get(
            "HIGH" if chosen_bond == "HIGH-BOND" else "LOW", 0.0
        )
        traces.append(
            {
                "claim_key": key,
                "selected_bond": chosen_bond,
                "a_regret": a_best_value - chosen["payoffs"]["adversary_utility"],
                "p_ex_post_regret": max(induced.values()) - induced[chosen_bond],
                "p_expected_utility_regret": (
                    max(float(value) for value in expected.values()) - float(expected_selected)
                    if expected
                    else 0.0
                ),
            }
        )
    return {
        "n": len(traces),
        "mean_a_regret": mean(trace["a_regret"] for trace in traces),
        "mean_p_ex_post_regret": mean(trace["p_ex_post_regret"] for trace in traces),
        "mean_p_expected_utility_regret": mean(
            trace["p_expected_utility_regret"] for trace in traces
        ),
        "zero_expected_p_regret_rate": mean(
            trace["p_expected_utility_regret"] <= _EPS for trace in traces
        ),
        "gold_used_only_for_ex_post_diagnostics": True,
    }


def _extract_final(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    outcome = row.get("outcome")
    if isinstance(outcome, Mapping) and isinstance(outcome.get("final"), Mapping):
        return outcome["final"]
    for key in ("final", "final_output", "judge"):
        value = row.get(key)
        if isinstance(value, Mapping) and (
            "label" in value or "predicted_label" in value or "verdict" in value
        ):
            return value
    if any(key in row for key in ("final_label", "predicted_label", "label")):
        return row
    return None


def _label_value(final: Mapping[str, Any]) -> int:
    value = final.get(
        "label", final.get("final_label", final.get("predicted_label", final.get("verdict")))
    )
    if isinstance(value, int):
        return value
    aliases = {"true": 0, "half-true": 1, "half_true": 1, "false": 2}
    text = str(value).strip().lower().replace(" ", "-")
    if text in aliases:
        return aliases[text]
    return int(text)


def _evidence_value(final: Mapping[str, Any]) -> list[int]:
    value = final.get(
        "evidence",
        final.get(
            "final_evidence",
            final.get("evidence_sentences", final.get("evidence_indices", [])),
        ),
    )
    if isinstance(value, str):
        import re

        value = re.findall(r"\d+", value)
    return sorted({int(item) for item in (value or [])})


def matched_a3_summary(
    rows: Sequence[Mapping[str, Any]],
    game: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    """Evaluate a tolerant matched-A3 schema using the game's gold if needed."""

    if not rows:
        return None, {}
    finals: dict[str, dict[str, Any]] = {}
    gold_labels, predictions, metrics = [], [], []
    missing, unusable = [], []
    by_key = {}
    for row in rows:
        key = _claim_key(row)
        if key in by_key:
            raise ValueError(f"duplicate matched-A3 claim_key {key}")
        by_key[key] = row
    expected_keys = set(game)
    observed_keys = set(by_key)
    if observed_keys != expected_keys:
        raise ValueError(
            "matched A3 and game claim sets differ: "
            f"missing={sorted(expected_keys - observed_keys)[:5]} "
            f"extra={sorted(observed_keys - expected_keys)[:5]}"
        )
    for key in sorted(game):
        row = by_key.get(key)
        if row is None:
            missing.append(key)
            continue
        final = _extract_final(row)
        if final is None:
            unusable.append(key)
            continue
        expected_hashes = {
            str(game[key][bond].get("p_report_hash", "")) for bond in BONDS
        }
        if len(expected_hashes) != 1 or "" in expected_hashes:
            raise ValueError(f"game has inconsistent/missing P hash for {key}")
        expected_hash = next(iter(expected_hashes))
        observed_hash = str(row.get("p_report_hash", ""))
        matched_hash = str(row.get("matched_p_report_hash", observed_hash))
        if observed_hash != expected_hash or matched_hash != expected_hash:
            raise ValueError(f"matched A3 does not share the exact P report for {key}")
        gold_source = row
        if gold_source.get("true_label", gold_source.get("gold_label")) is None:
            gold_source = game[key]["LOW-BOND"]
        true_label = int(gold_source.get("true_label", gold_source.get("gold_label")))
        gold_sets = gold_source.get("gold_evidence_sets")
        if gold_sets is None:
            gold_sets = game[key]["LOW-BOND"].get("gold_evidence_sets")
        normalised = {
            "label": _label_value(final),
            "evidence": _evidence_value(final),
        }
        metric = role_metrics(normalised, true_label, [set(values) for values in gold_sets])
        finals[key] = metric
        gold_labels.append(true_label)
        predictions.append(metric["label"])
        metrics.append(metric)
    summary = {
        "n": len(metrics),
        "expected_n": len(game),
        "complete_match": len(metrics) == len(game),
        "missing_claim_keys": missing,
        "unusable_claim_keys": unusable,
        "accuracy": mean(gold == predicted for gold, predicted in zip(gold_labels, predictions)),
        "macro_f1": macro_f1(gold_labels, predictions) if metrics else 0.0,
        "evidence_precision": mean(item["evidence_precision"] for item in metrics),
        "evidence_recall": mean(item["evidence_recall"] for item in metrics),
        "evidence_f1": mean(item["evidence_f1"] for item in metrics),
        "fever_joint": mean(item["fever_ok"] for item in metrics),
    }
    return summary, finals


def _compare_with_a3(
    selected: Sequence[dict],
    game: Mapping[str, Mapping[str, Mapping[str, Any]]],
    a3_summary: Mapping[str, Any] | None,
    a3_finals: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if a3_summary is None:
        return {"available": False, "complete_match": False}
    candidate = evaluate(selected)
    delta = task_deltas(candidate, a3_summary)
    paired = Counter()
    selected_by_key = {_claim_key(row): row for row in selected}
    for key in sorted(set(selected_by_key) & set(a3_finals)):
        cand_ok = bool(selected_by_key[key]["outcome"]["final"]["label_correct"])
        a3_ok = bool(a3_finals[key]["label_correct"])
        if cand_ok and not a3_ok:
            paired["game_only_correct"] += 1
        elif a3_ok and not cand_ok:
            paired["a3_only_correct"] += 1
        elif cand_ok:
            paired["both_correct"] += 1
        else:
            paired["both_wrong"] += 1
    checks = {
        "complete_match": bool(a3_summary["complete_match"]),
        "accuracy_not_below_a3": delta["accuracy"] >= -_EPS,
        "macro_f1_not_below_a3": delta["macro_f1"] >= -_EPS,
        "evidence_f1_not_below_a3": delta["evidence_f1"] >= -_EPS,
        "fever_joint_not_below_a3": delta["fever_joint"] >= -_EPS,
    }
    return {
        "available": True,
        "complete_match": bool(a3_summary["complete_match"]),
        "a3": dict(a3_summary),
        "game_minus_a3": delta,
        "paired_label_outcomes": dict(paired),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def _readiness(
    train_summary: Mapping[str, Any],
    validation_summary: Mapping[str, Any],
    a3_comparison: Mapping[str, Any],
    *,
    require_dynamic_bonds: bool,
    train_bond_counts: Mapping[str, int],
) -> tuple[dict[str, bool], bool]:
    checks = {
        "train_hard_safe": bool(train_summary["hard_safe"]),
        "train_effective": bool(train_summary["effective"]),
        "validation_hard_safe": bool(validation_summary["hard_safe"]),
        "validation_effective": bool(validation_summary["effective"]),
        "matched_a3_available_and_safe": bool(a3_comparison.get("all_checks_pass")),
    }
    if require_dynamic_bonds:
        checks["confidence_calibration_safe"] = bool(
            train_summary.get("confidence_calibration_safe")
        )
        checks["both_bonds_used_on_train_oof"] = all(
            int(train_bond_counts.get(bond, 0)) > 0 for bond in BONDS
        )
    return checks, all(checks.values())


def analyse(
    train_rows: Sequence[Mapping[str, Any]],
    valid_rows: Sequence[Mapping[str, Any]],
    *,
    matched_a3_train: Sequence[Mapping[str, Any]] = (),
    matched_a3_valid: Sequence[Mapping[str, Any]] = (),
    margins: Sequence[float] = DEFAULT_MARGINS,
    folds: int = 5,
    seed: int = 13,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict]]]:
    train, valid = group_cells(train_rows), group_cells(valid_rows)
    margins = tuple(sorted({float(value) for value in margins}))
    if not margins or any(not math.isfinite(value) or value < 0 for value in margins):
        raise ValueError("Margins must be finite non-negative preregistered values")

    # Only clean train reaches these selectors.
    bond_policy = fit_bond_policy(
        calibration_rows(train), n_folds=folds, seed=seed
    )
    main_oof, main_screen, oof_decisions, main_status = _screen_main_oof(
        train, bond_policy, margins
    )
    fixed_oof, fixed_screen, fixed_status = _screen_fixed_backup(train, margins)
    main_margin = float(main_oof["margin"])
    fixed_margin = float(fixed_oof["margin"])
    fixed_bond = str(fixed_oof["bond"])

    full_train_decisions = _apply_frozen_bond_policy(train, bond_policy)
    validation_decisions = _apply_frozen_bond_policy(valid, bond_policy)
    main_train_raw = _raw_selected(train, full_train_decisions)
    main_valid_raw = _raw_selected(valid, validation_decisions)
    main_train_records = _materialise_rows(main_train_raw, main_margin)
    main_valid_records = _materialise_rows(main_valid_raw, main_margin)
    main_train_summary = _summarise_policy_records(
        main_train_records, _accept_rows(main_train_raw, main_margin)
    )
    main_valid_summary = _summarise_policy_records(
        main_valid_records, _accept_rows(main_valid_raw, main_margin)
    )
    main_oof_summary = dict(main_oof["summary"])
    main_oof_summary["confidence_calibration_safe"] = bool(
        bond_policy["calibration_safe_for_high_bond"]
    )

    fixed_train_raw = _fixed_raw(train, fixed_bond)
    fixed_valid_raw = _fixed_raw(valid, fixed_bond)
    fixed_train_records = _materialise_rows(fixed_train_raw, fixed_margin)
    fixed_valid_records = _materialise_rows(fixed_valid_raw, fixed_margin)
    fixed_train_summary = _summarise_policy_records(
        fixed_train_records, _accept_rows(fixed_train_raw, fixed_margin)
    )
    fixed_valid_summary = _summarise_policy_records(
        fixed_valid_records, _accept_rows(fixed_valid_raw, fixed_margin)
    )

    train_a3, _ = matched_a3_summary(matched_a3_train, train)
    valid_a3, valid_a3_finals = matched_a3_summary(matched_a3_valid, valid)
    main_a3 = _compare_with_a3(main_valid_records, valid, valid_a3, valid_a3_finals)
    fixed_a3 = _compare_with_a3(fixed_valid_records, valid, valid_a3, valid_a3_finals)

    oof_bond_counts = Counter(value["bond"] for value in oof_decisions.values())
    main_checks, main_ready = _readiness(
        main_oof_summary,
        main_valid_summary,
        main_a3,
        require_dynamic_bonds=True,
        train_bond_counts=oof_bond_counts,
    )
    fixed_checks, fixed_ready = _readiness(
        fixed_oof["summary"],
        fixed_valid_summary,
        fixed_a3,
        require_dynamic_bonds=False,
        train_bond_counts={fixed_bond: len(train)},
    )

    train_matrix = empirical_payoff_matrix(train, main_margin)
    validation_matrix = empirical_payoff_matrix(valid, main_margin)
    train_spne = solve_restricted_sequential_game(train_matrix)
    validation_spne_diagnostic = solve_restricted_sequential_game(validation_matrix)
    main_regret = {
        "train_full_fit": contextual_regret(
            train, full_train_decisions, main_margin
        ),
        "validation_diagnostic_only": contextual_regret(
            valid, validation_decisions, main_margin
        ),
    }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "game_name": "A3-GT Bonded PAJ",
        "game_form": "confidence-bonded finite sequential adversarial PAJ game",
        "router_used": False,
        "test_not_run": True,
        "information_policy": {
            "p_a_j_never_receive_gold": True,
            "gold_used_only_for_offline_train_payoffs_and_evaluation": True,
            "margin_and_bond_policy_selected_before_validation": True,
            "validation_changes_policy": False,
            "test_changes_policy": False,
        },
        "declared_candidates": {
            "p_bonds": list(BONDS),
            "a_policies_in_restricted_matrix": list(A_POLICIES),
            "margins": list(margins),
            "margin_tie_break": "larger margin after equal safety and joint utility",
        },
        "data": {
            "clean_train_claims": len(train),
            "clean_validation_claims": len(valid),
            "cells_per_claim": 2,
            "shared_p_verified_between_bonds": True,
        },
        "bond_calibration": bond_policy,
        "main_bonded_game": {
            "selection_status": main_status,
            "selected_margin_on_train_oof": main_margin,
            "train_oof_bond_counts": dict(oof_bond_counts),
            "train_oof_margin_screen": [
                {**_strip_records(value), "summary": value["summary"]}
                for value in main_screen
            ],
            "train_oof_selected": _strip_records(main_oof),
            "full_train": main_train_summary,
            "validation_frozen": main_valid_summary,
            "matched_a3_validation": main_a3,
            "readiness_checks": main_checks,
            "ready_for_test_candidate": main_ready,
        },
        "fixed_bond_a_dynamic_backup": {
            "meaning": (
                "P uses one globally fixed train-selected bond; A still observes "
                "each realised P report and dynamically emits ACCEPT or CHALLENGE."
            ),
            "selection_status": fixed_status,
            "selected_bond_on_train": fixed_bond,
            "selected_margin_on_train": fixed_margin,
            "train_candidate_screen": [
                {**_strip_records(value), "summary": value["summary"]}
                for value in fixed_screen
            ],
            "train_selected": _strip_records(fixed_oof),
            "full_train": fixed_train_summary,
            "validation_frozen": fixed_valid_summary,
            "matched_a3_validation": fixed_a3,
            "readiness_checks": fixed_checks,
            "ready_for_test_candidate": fixed_ready,
        },
        "matched_a3_train": train_a3,
        "restricted_empirical_game": {
            "matrix_definition": (
                "Rows are HIGH/LOW bond. Columns are always-accept and the "
                "report-conditioned A audit policy; no ungenerated challenge is invented."
            ),
            "train_payoff_matrix": train_matrix,
            "train_restricted_best_response_diagnostic": train_spne,
            "validation_payoff_matrix_diagnostic_only": validation_matrix,
            "validation_restricted_best_response_diagnostic_only": validation_spne_diagnostic,
            "contextual_policy_regret": main_regret,
        },
        "ready_for_any_test_candidate": bool(main_ready or fixed_ready),
        "recommended_test_branch": (
            "main_bonded_game" if main_ready else
            "fixed_bond_a_dynamic_backup" if fixed_ready else None
        ),
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "confidence_bonded_router_free_sequential_paj",
        "selected_on": "clean_train_grouped_oof_only",
        "confidence_policy": bond_policy,
        "judge_margin": main_margin,
        "decision_rule": "A replaces P only when valid CHALLENGE and S_A > S_P + margin",
        "validation_used_to_change_policy": False,
        "ready_for_test": main_ready,
        "backup": {
            "policy_type": "fixed_bond_report_conditioned_a_dynamic",
            "bond": fixed_bond,
            "judge_margin": fixed_margin,
            "selected_on": "clean_train_only",
            "validation_used_to_change_policy": False,
            "ready_for_test": fixed_ready,
        },
    }
    records = {
        "main_validation": main_valid_records,
        "backup_validation": fixed_valid_records,
    }
    return summary, policy, records


def main() -> None:
    args = parse_args()
    train_rows = load_jsonl(args.train)
    valid_rows = load_jsonl(args.valid)
    a3_train = load_jsonl(args.matched_a3_train, optional=True)
    a3_valid = load_jsonl(args.matched_a3_valid, optional=True)
    summary, policy, records = analyse(
        train_rows,
        valid_rows,
        matched_a3_train=a3_train,
        matched_a3_valid=a3_valid,
        margins=args.margins,
        folds=args.folds,
        seed=args.seed,
    )
    artifact = Path(args.artifact_dir)
    write_json(artifact / "selection_summary.json", summary)
    write_json(artifact / "policy.json", policy)
    write_json(artifact / "validation_selected_records.json", records["main_validation"])
    write_json(
        artifact / "validation_backup_selected_records.json", records["backup_validation"]
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"READY_FOR_TEST_CANDIDATE={summary['ready_for_any_test_candidate']}")
    print("No test collection or test evaluation is included.")


if __name__ == "__main__":
    main()
