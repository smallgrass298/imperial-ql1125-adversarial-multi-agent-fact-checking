"""Nested grouped-OOF selector over Llama-A and Qwen-A candidates.

Gold is used only to construct training targets and post-selection metrics.  No
gold-derived value enters ``observable_features`` or the deployment rule.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from game_theory_experiments_v5_full.metrics import macro_f1
from game_theory_experiments_v15_final_dynamic_paj.config import A_ACTIONS, P_ACTIONS
from game_theory_experiments_v15_final_dynamic_paj.io_utils import load_jsonl, write_json
from game_theory_experiments_v15_final_dynamic_paj.payoff import materialise
from game_theory_experiments_v15_final_dynamic_paj.value_model import RidgeValueModel, hashed_text

from .config import (
    ACTIVE_ACTIONS,
    ARTIFACT_DIR,
    BENEFIT_MARGINS,
    FOLDS,
    HARM_LIMITS,
    INNER_FOLDS,
    MAX_ACCURACY_LOSS,
    MAX_FEVER_LOSS,
    MAX_HARMFUL_SWITCH_RATE,
    MODEL_NAMES,
    RIDGE_ALPHA,
    SEED,
    TEXT_DIMENSION,
)


EPS = 1.0e-12
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    pkg = "game_theory_experiments_v15_final_dynamic_paj"
    parser.add_argument("--homogeneous", default=f"{pkg}/rollouts/valid_game.jsonl")
    parser.add_argument(
        "--heterogeneous", default=f"{pkg}/heterogeneity/valid_different_a_model.jsonl"
    )
    parser.add_argument("--output", default=str(ARTIFACT_DIR / "selector_summary.json"))
    parser.add_argument("--records-output", default=str(ARTIFACT_DIR / "oof_selected_records.json"))
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def _mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _hash_report(report: Mapping | None) -> str:
    report = report or {}
    raw = report.get("raw_output")
    payload = raw if raw not in (None, "") else (
        int(report.get("label", -1)),
        tuple(sorted(map(int, report.get("evidence", [])))),
        str(report.get("reason", "")),
    )
    return hashlib.sha256(repr(payload).encode()).hexdigest()


def _cell_key(row: Mapping) -> tuple[str, str, str]:
    return str(row["claim_key"]), str(row["p_action"]), str(row["a_action"])


def _balanced_folds(claim_keys: Sequence[str], folds: int, seed: int) -> dict[str, int]:
    """Deterministically balance complete claims across folds."""

    ordered = sorted(
        set(map(str, claim_keys)),
        key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest(),
    )
    if len(ordered) < 2:
        raise ValueError("at least two claims are required")
    folds = max(2, min(int(folds), len(ordered)))
    return {key: index % folds for index, key in enumerate(ordered)}


def _safe_float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _normalise_score(value) -> float:
    return max(-10.0, min(10.0, _safe_float(value))) / 10.0


def observable_features(row: Mapping, model_name: str) -> np.ndarray:
    """Features available after A and the fixed Judge speak, before gold scoring."""

    p = row.get("proposer") or {}
    a = row.get("adversary") or row.get("adversary_candidate") or {}
    j = row.get("judge") or {}
    p_e = set(map(int, p.get("evidence", [])))
    a_e = set(map(int, a.get("evidence", [])))
    union = p_e | a_e
    p_label = int(p.get("label", -1))
    a_label = int(a.get("label", -1))
    p_score = _safe_float(j.get("p_linear_score"))
    a_score = _safe_float(j.get("a_linear_score"))
    text = "\n".join(
        (
            str(row.get("statement", "")),
            str(row.get("numbered_ruling", "")),
            "P_REASON " + str(p.get("reason", "")),
            "A_REASON " + str(a.get("reason", "")),
        )
    )
    text_vector = hashed_text(text, TEXT_DIMENSION)
    structured = np.asarray(
        [
            float(model_name == "LLAMA_A"),
            float(model_name == "QWEN_A"),
            float(row.get("p_action") == "P-DIRECT"),
            float(row.get("p_action") == "P-DECOMPOSE"),
            float(row.get("a_action") == "A-LABEL-CHALLENGE"),
            float(row.get("a_action") == "A-EVIDENCE-CHALLENGE"),
            *(float(p_label == label) for label in (0, 1, 2)),
            *(float(a_label == label) for label in (0, 1, 2)),
            float(p_label != a_label),
            min(len(p_e), 20) / 20.0,
            min(len(a_e), 20) / 20.0,
            len(p_e & a_e) / len(union) if union else 1.0,
            min(len(a_e - p_e), 20) / 20.0,
            min(len(p_e - a_e), 20) / 20.0,
            min(len(WORD_RE.findall(str(p.get("reason", "")))), 100) / 100.0,
            min(len(WORD_RE.findall(str(a.get("reason", "")))), 100) / 100.0,
            float(bool(a.get("parsed_ok"))),
            float(bool(a.get("protocol_valid"))),
            float(str(a.get("action", "NO_CHANGE")) != "NO_CHANGE"),
            float(bool(j.get("parsed_ok"))),
            float(j.get("selected_side") == "A"),
            _normalise_score(p_score),
            _normalise_score(a_score),
            _normalise_score(a_score - p_score),
        ],
        dtype=np.float64,
    )
    return np.concatenate([text_vector, structured])


@dataclass
class Candidate:
    claim_key: str
    p_action: str
    model_name: str
    a_action: str
    row: dict
    features: np.ndarray
    task_value: float
    contribution: float
    valid_change: bool

    @property
    def identity(self) -> str:
        return f"{self.model_name}|{self.a_action}"


@dataclass
class Context:
    claim_key: str
    p_action: str
    p_row: dict
    p_task_value: float
    candidates: list[Candidate]

    @property
    def context_id(self) -> str:
        return f"{self.claim_key}|{self.p_action}"


def _index_unique(rows: Sequence[Mapping], name: str) -> dict[tuple[str, str, str], dict]:
    result = {}
    for raw in rows:
        key = _cell_key(raw)
        if key in result:
            raise ValueError(f"duplicate {name} cell: {key}")
        result[key] = dict(raw)
    return result


def build_contexts(homogeneous_raw: Sequence[Mapping], heterogeneous_raw: Sequence[Mapping]):
    homo_all = _index_unique(homogeneous_raw, "homogeneous")
    hetero = _index_unique(heterogeneous_raw, "heterogeneous")
    if not hetero or set(hetero) - set(homo_all):
        raise ValueError("heterogeneous cells are empty or unmatched")
    claims = sorted({key[0] for key in hetero})
    expected = set(itertools.product(P_ACTIONS, A_ACTIONS))
    for claim in claims:
        observed = {(key[1], key[2]) for key in hetero if key[0] == claim}
        if observed != expected:
            raise ValueError(f"heterogeneous matrix is incomplete for {claim}")

    homo_models, hetero_models, judge_models = set(), set(), set()
    contexts = []
    for claim in claims:
        for p_action in P_ACTIONS:
            accept_key = (claim, p_action, "A-ACCEPT")
            p_row = materialise(homo_all[accept_key])
            shared_p_hash = _hash_report(homo_all[accept_key].get("proposer"))
            p_value = float(p_row["payoffs"]["features"]["p_task_value"])
            candidates = []
            for action in ACTIVE_ACTIONS:
                key = (claim, p_action, action)
                left_raw, right_raw = homo_all[key], hetero[key]
                if (
                    left_raw.get("statement") != right_raw.get("statement")
                    or left_raw.get("numbered_ruling") != right_raw.get("numbered_ruling")
                    or left_raw.get("offline_targets") != right_raw.get("offline_targets")
                    or _hash_report(left_raw.get("proposer")) != _hash_report(right_raw.get("proposer"))
                    or _hash_report(left_raw.get("proposer")) != shared_p_hash
                ):
                    raise ValueError(f"non-model confound in {key}")
                homo_models.add((left_raw.get("models") or {}).get("A"))
                hetero_models.add((right_raw.get("models") or {}).get("A"))
                judge_models.add((left_raw.get("models") or {}).get("J"))
                if (left_raw.get("models") or {}).get("J") != (right_raw.get("models") or {}).get("J"):
                    raise ValueError(f"Judge model changed in {key}")
                for model_name, raw in zip(MODEL_NAMES, (left_raw, right_raw)):
                    row = materialise(raw)
                    a = row.get("adversary") or {}
                    valid = bool(
                        a.get("parsed_ok")
                        and a.get("protocol_valid")
                        and str(a.get("action", "NO_CHANGE")) != "NO_CHANGE"
                    )
                    task = float(row["payoffs"]["features"]["direct_a_task_value"])
                    candidates.append(
                        Candidate(
                            claim_key=claim,
                            p_action=p_action,
                            model_name=model_name,
                            a_action=action,
                            row=row,
                            features=observable_features(row, model_name),
                            task_value=task,
                            contribution=task - p_value,
                            valid_change=valid,
                        )
                    )
            contexts.append(Context(claim, p_action, p_row, p_value, candidates))
    if len(homo_models) != 1 or len(hetero_models) != 1 or homo_models == hetero_models:
        raise ValueError("the A-model intervention is not genuinely heterogeneous")
    return contexts, {
        "homogeneous_A": next(iter(homo_models)),
        "heterogeneous_A": next(iter(hetero_models)),
        "fixed_J": next(iter(judge_models)) if len(judge_models) == 1 else sorted(judge_models),
    }


def _fit_models(contexts: Sequence[Context]):
    candidates = [candidate for context in contexts for candidate in context.candidates]
    return (
        RidgeValueModel.fit(
            [candidate.features for candidate in candidates],
            [candidate.contribution for candidate in candidates],
            alpha=RIDGE_ALPHA,
        ),
        RidgeValueModel.fit(
            [candidate.features for candidate in candidates],
            [float(candidate.contribution < -EPS) for candidate in candidates],
            alpha=RIDGE_ALPHA,
        ),
    )


def _predict(contexts: Sequence[Context], benefit_model, harm_model):
    result = {}
    for context in contexts:
        result[context.context_id] = {
            candidate.identity: {
                "benefit": benefit_model.predict_one(candidate.features),
                "harm": min(1.0, max(0.0, harm_model.predict_one(candidate.features))),
            }
            for candidate in context.candidates
        }
    return result


def _select(context: Context, predictions: Mapping, margin: float, harm_limit: float):
    eligible = []
    for candidate in context.candidates:
        estimate = predictions[candidate.identity]
        if (
            candidate.valid_change
            and estimate["benefit"] > float(margin)
            and estimate["harm"] <= float(harm_limit)
        ):
            eligible.append((estimate["benefit"], -estimate["harm"], candidate.identity, candidate))
    return max(eligible, default=(0.0, 0.0, "P", None))[-1]


def _report(candidate: Candidate | None, context: Context) -> Mapping:
    return (
        candidate.row["role_metrics"]["direct_adversary"]
        if candidate is not None
        else context.p_row["role_metrics"]["proposer"]
    )


def _selection_rows(contexts: Sequence[Context], predictions: Mapping, margin: float, harm_limit: float):
    result = []
    for context in contexts:
        candidate = _select(context, predictions[context.context_id], margin, harm_limit)
        report = _report(candidate, context)
        contribution = candidate.contribution if candidate else 0.0
        result.append(
            {
                "claim_key": context.claim_key,
                "p_action": context.p_action,
                "source": candidate.model_name if candidate else "P",
                "action": candidate.a_action if candidate else "A-ACCEPT",
                "candidate_identity": candidate.identity if candidate else "P",
                "contribution": contribution,
                "p_task_value": context.p_task_value,
                "selected_task_value": context.p_task_value + contribution,
                "report": dict(report),
                "true_label": int(context.p_row["offline_gold"]["true_label"]),
                "prediction": (
                    dict(predictions[context.context_id].get(candidate.identity, {}))
                    if candidate else {"benefit": 0.0, "harm": 0.0}
                ),
            }
        )
    return result


def evaluate(rows: Sequence[Mapping]) -> dict:
    rows = list(rows)
    gold = [int(row["true_label"]) for row in rows]
    pred = [int(row["report"].get("label", -1)) for row in rows]
    switched = [row for row in rows if row["source"] != "P"]
    harmful = [row for row in switched if float(row["contribution"]) < -EPS]
    beneficial = [row for row in switched if float(row["contribution"]) > EPS]
    return {
        "n": len(rows),
        "accuracy": _mean(g == p for g, p in zip(gold, pred)),
        "macro_f1": macro_f1(gold, pred),
        "evidence_precision": _mean(row["report"].get("evidence_precision", 0.0) for row in rows),
        "evidence_recall": _mean(row["report"].get("evidence_recall", 0.0) for row in rows),
        "evidence_f1": _mean(row["report"].get("evidence_f1", 0.0) for row in rows),
        "fever_joint": _mean(row["report"].get("fever_ok", False) for row in rows),
        "mean_task_value": _mean(row["selected_task_value"] for row in rows),
        "mean_gain_over_same_p": _mean(row["contribution"] for row in rows),
        "switches": len(switched),
        "switch_rate": len(switched) / len(rows) if rows else 0.0,
        "beneficial_switches": len(beneficial),
        "harmful_switches": len(harmful),
        "beneficial_switch_precision": len(beneficial) / len(switched) if switched else 0.0,
        "harmful_switch_rate": len(harmful) / len(switched) if switched else 0.0,
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "action_counts": dict(Counter(row["action"] for row in rows)),
    }


def _same_p_rows(contexts: Sequence[Context]):
    return [
        {
            "claim_key": context.claim_key,
            "p_action": context.p_action,
            "source": "P",
            "action": "A-ACCEPT",
            "candidate_identity": "P",
            "contribution": 0.0,
            "p_task_value": context.p_task_value,
            "selected_task_value": context.p_task_value,
            "report": dict(context.p_row["role_metrics"]["proposer"]),
            "true_label": int(context.p_row["offline_gold"]["true_label"]),
            "prediction": {"benefit": 0.0, "harm": 0.0},
        }
        for context in contexts
    ]


def _judge_rows(contexts: Sequence[Context], allowed_models: set[str]):
    rows = []
    for context in contexts:
        eligible = []
        for candidate in context.candidates:
            if candidate.model_name not in allowed_models or not candidate.valid_change:
                continue
            judge = candidate.row.get("judge") or {}
            if not judge.get("parsed_ok"):
                continue
            gap = _safe_float(judge.get("a_linear_score")) - _safe_float(judge.get("p_linear_score"))
            if judge.get("selected_side") == "A" and gap > 0.0:
                eligible.append((gap, candidate.identity, candidate))
        candidate = max(eligible, default=(0.0, "P", None))[-1]
        rows.extend(_selection_rows([context], {context.context_id: {
            value.identity: {"benefit": (1.0 if value is candidate else -1.0), "harm": 0.0}
            for value in context.candidates
        }}, 0.0, 1.0))
    return rows


def _oracle_rows(contexts: Sequence[Context]):
    rows = []
    for context in contexts:
        candidate = max(
            [candidate for candidate in context.candidates if candidate.valid_change],
            key=lambda item: (item.contribution, item.identity),
            default=None,
        )
        if candidate is not None and candidate.contribution <= EPS:
            candidate = None
        predictions = {
            context.context_id: {
                value.identity: {
                    "benefit": 1.0 if value is candidate else -1.0,
                    "harm": 0.0,
                }
                for value in context.candidates
            }
        }
        rows.extend(_selection_rows([context], predictions, 0.0, 1.0))
    return rows


def _inner_oof_predictions(contexts: Sequence[Context], seed: int):
    claims = sorted({context.claim_key for context in contexts})
    fold_map = _balanced_folds(claims, min(INNER_FOLDS, len(claims)), seed)
    predictions = {}
    for fold in sorted(set(fold_map.values())):
        train = [context for context in contexts if fold_map[context.claim_key] != fold]
        held = [context for context in contexts if fold_map[context.claim_key] == fold]
        benefit, harm = _fit_models(train)
        predictions.update(_predict(held, benefit, harm))
    return predictions


def _choose_threshold(contexts: Sequence[Context], predictions: Mapping):
    baseline = evaluate(_same_p_rows(contexts))
    values = []
    for margin, harm_limit in itertools.product(BENEFIT_MARGINS, HARM_LIMITS):
        rows = _selection_rows(contexts, predictions, margin, harm_limit)
        metrics = evaluate(rows)
        safe = bool(
            metrics["accuracy"] >= baseline["accuracy"] - MAX_ACCURACY_LOSS
            and metrics["fever_joint"] >= baseline["fever_joint"] - MAX_FEVER_LOSS
            and metrics["harmful_switch_rate"] <= MAX_HARMFUL_SWITCH_RATE + EPS
        )
        values.append((safe, metrics["mean_gain_over_same_p"], -metrics["harmful_switches"], -metrics["switches"], -margin if math.isfinite(margin) else -1e9, margin, harm_limit))
    safe_values = [value for value in values if value[0]]
    selected = max(safe_values or values)
    return float(selected[-2]), float(selected[-1])


def nested_grouped_oof(contexts: Sequence[Context], folds: int, seed: int):
    claims = sorted({context.claim_key for context in contexts})
    fold_map = _balanced_folds(claims, folds, seed)
    selected_rows, fold_details = [], []
    for fold in sorted(set(fold_map.values())):
        train = [context for context in contexts if fold_map[context.claim_key] != fold]
        held = [context for context in contexts if fold_map[context.claim_key] == fold]
        inner_predictions = _inner_oof_predictions(train, seed + 1000 + fold)
        margin, harm_limit = _choose_threshold(train, inner_predictions)
        benefit, harm = _fit_models(train)
        held_predictions = _predict(held, benefit, harm)
        rows = _selection_rows(held, held_predictions, margin, harm_limit)
        selected_rows.extend(rows)
        fold_details.append({
            "fold": fold,
            "train_claims": len({context.claim_key for context in train}),
            "held_out_claims": len({context.claim_key for context in held}),
            "benefit_margin": None if not math.isfinite(margin) else margin,
            "harm_limit": harm_limit,
            "held_out_metrics": evaluate(rows),
        })
    return selected_rows, fold_details, fold_map


def _bootstrap_claim_delta(rows: Sequence[Mapping], seed: int, samples: int = 5000):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["claim_key"])].append(float(row["contribution"]))
    values = [_mean(grouped[key]) for key in sorted(grouped)]
    observed = _mean(values)
    rng = random.Random(seed)
    boot = sorted(_mean(rng.choice(values) for _ in values) for _ in range(samples))
    return {
        "unit": "claim (both P actions resampled together)",
        "observed_mean_gain": observed,
        "bootstrap_95_ci": [boot[int(0.025 * samples)], boot[int(0.975 * samples) - 1]],
        "bootstrap_probability_positive": _mean(value > 0.0 for value in boot),
        "samples": samples,
    }


def run(homogeneous_raw, heterogeneous_raw, folds: int = FOLDS, seed: int = SEED):
    contexts, models = build_contexts(homogeneous_raw, heterogeneous_raw)
    learned_rows, fold_details, fold_map = nested_grouped_oof(contexts, folds, seed)
    same_p_rows = _same_p_rows(contexts)
    controls = {
        "same_p": evaluate(same_p_rows),
        "llama_a_judge_only": evaluate(_judge_rows(contexts, {"LLAMA_A"})),
        "qwen_a_judge_only": evaluate(_judge_rows(contexts, {"QWEN_A"})),
        "union_judge_only": evaluate(_judge_rows(contexts, set(MODEL_NAMES))),
        "nested_grouped_oof_selector": evaluate(learned_rows),
        "union_candidate_oracle": evaluate(_oracle_rows(contexts)),
    }
    bootstrap = _bootstrap_claim_delta(learned_rows, seed)
    learned = controls["nested_grouped_oof_selector"]
    baseline = controls["same_p"]
    oracle_gain = controls["union_candidate_oracle"]["mean_gain_over_same_p"]
    checks = {
        "oof_mean_gain_positive": learned["mean_gain_over_same_p"] > EPS,
        "accuracy_safe": learned["accuracy"] >= baseline["accuracy"] - MAX_ACCURACY_LOSS,
        "fever_safe": learned["fever_joint"] >= baseline["fever_joint"] - MAX_FEVER_LOSS,
        "harmful_switch_rate_bounded": learned["harmful_switch_rate"] <= MAX_HARMFUL_SWITCH_RATE,
        "both_a_models_selected": all(learned["source_counts"].get(name, 0) > 0 for name in MODEL_NAMES),
        "not_all_accept": learned["switches"] > 0,
        "claim_bootstrap_lower_bound_nonnegative": bootstrap["bootstrap_95_ci"][0] >= 0.0,
    }
    summary = {
        "schema_version": "v15.1-heterogeneous-selector-diagnostic-1",
        "diagnostic_only": True,
        "test_set_used": False,
        "gold_free_deployment_features": True,
        "gold_usage": {
            "training": "candidate contribution and harm targets inside training folds only",
            "threshold_selection": "inner grouped OOF training claims only",
            "held_out_prediction": "never uses the held-out claim gold",
            "oracle": "post-selection diagnostic upper bound only",
        },
        "data": {
            "claims": len({context.claim_key for context in contexts}),
            "claim_p_contexts": len(contexts),
            "active_candidates_per_context": len(contexts[0].candidates) if contexts else 0,
            "outer_folds": len(set(fold_map.values())),
            "grouping_unit": "claim_key",
            "models": models,
        },
        "controls": controls,
        "selector_bootstrap": bootstrap,
        "oracle_gain_captured": (
            learned["mean_gain_over_same_p"] / oracle_gain if oracle_gain > EPS else None
        ),
        "outer_fold_details": fold_details,
        "readiness_checks": checks,
        "ready_for_full_train_selector_collection": all(checks.values()),
        "interpretation": (
            "A positive, safe OOF result supports collecting a larger train/validation heterogeneous set. "
            "A failure means the current observable features cannot reliably identify the complementary "
            "Qwen/Llama candidates; it does not erase the candidate-oracle finding."
        ),
    }
    return summary, learned_rows


def main():
    args = parse_args()
    homogeneous = load_jsonl(args.homogeneous)
    heterogeneous = load_jsonl(args.heterogeneous)
    if not homogeneous or not heterogeneous:
        raise SystemExit(
            "Missing V15 heterogeneity rollouts. Run this on HPC after valid_game.jsonl and "
            "heterogeneity/valid_different_a_model.jsonl exist."
        )
    summary, rows = run(homogeneous, heterogeneous, args.folds, args.seed)
    write_json(args.output, summary)
    write_json(args.records_output, rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
