"""Train grouped-OOF one-stage and two-stage V15 A-selection policies.

Deployment order:
  1. opportunity detector sees only public context and P;
  2. if active, both A challenge reports are generated;
  3. candidate ranker sees P/A reports but no Judge and no gold;
  4. the already-collected single Judge decision for the chosen candidate is
     applied.  Other candidates' Judge results never enter selection features.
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
from game_theory_experiments_v15_final_dynamic_paj.value_model import (
    RidgeValueModel,
    hashed_text,
    p_features,
)

from .config import (
    ARTIFACT_DIR,
    BENEFIT_MARGINS,
    FOLDS,
    HARM_LIMITS,
    MAX_ACCURACY_LOSS,
    MAX_FEVER_LOSS,
    MAX_HARMFUL_SWITCH_RATE,
    MAX_MACRO_F1_LOSS,
    OPPORTUNITY_THRESHOLDS,
    RIDGE_ALPHA,
    SEED,
    TEXT_DIMENSION,
)


EPS = 1.0e-12
ACTIVE_ACTIONS = tuple(action for action in A_ACTIONS if action != "A-ACCEPT")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    base = "game_theory_experiments_v15_final_dynamic_paj/rollouts"
    parser.add_argument("--train", default=f"{base}/train_game.jsonl")
    parser.add_argument("--valid", default=f"{base}/valid_game.jsonl")
    parser.add_argument("--output", default=str(ARTIFACT_DIR / "summary.json"))
    parser.add_argument("--records-output", default=str(ARTIFACT_DIR / "validation_records.json"))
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


def _balanced_folds(claim_keys: Sequence[str], folds: int, seed: int) -> dict[str, int]:
    ordered = sorted(
        set(map(str, claim_keys)),
        key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest(),
    )
    if len(ordered) < 2:
        raise ValueError("at least two claims are required")
    folds = max(2, min(int(folds), len(ordered)))
    return {key: index % folds for index, key in enumerate(ordered)}


def candidate_features(row: Mapping) -> np.ndarray:
    """Post-A, pre-Judge features. Judge and offline fields are ignored."""

    p = row.get("proposer") or {}
    a = row.get("adversary") or {}
    p_e = set(map(int, p.get("evidence", [])))
    a_e = set(map(int, a.get("evidence", [])))
    union = p_e | a_e
    p_label, a_label = int(p.get("label", -1)), int(a.get("label", -1))
    text = "\n".join((
        str(row.get("statement", "")),
        str(row.get("numbered_ruling", "")),
        "P_REASON " + str(p.get("reason", "")),
        "A_REASON " + str(a.get("reason", "")),
    ))
    structured = np.asarray([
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
    ], dtype=np.float64)
    return np.concatenate([hashed_text(text, TEXT_DIMENSION), structured])


@dataclass
class Candidate:
    action: str
    row: dict
    features: np.ndarray
    contribution: float
    direct_contribution: float
    valid_change: bool


@dataclass
class Context:
    claim_key: str
    p_action: str
    accept_row: dict
    p_task_value: float
    p_features: np.ndarray
    candidates: list[Candidate]

    @property
    def context_id(self):
        return f"{self.claim_key}|{self.p_action}"

    @property
    def opportunity(self):
        return any(candidate.valid_change and candidate.contribution > EPS for candidate in self.candidates)


def build_contexts(raw_rows: Sequence[Mapping]):
    indexed = {}
    for raw in raw_rows:
        key = (str(raw["claim_key"]), str(raw["p_action"]), str(raw["a_action"]))
        if key in indexed:
            raise ValueError(f"duplicate cell: {key}")
        indexed[key] = dict(raw)
    claims = sorted({key[0] for key in indexed})
    expected = set(itertools.product(P_ACTIONS, A_ACTIONS))
    contexts = []
    for claim in claims:
        observed = {(key[1], key[2]) for key in indexed if key[0] == claim}
        if observed != expected:
            raise ValueError(f"incomplete 2x3 matrix for {claim}")
        for p_action in P_ACTIONS:
            accept_raw = indexed[(claim, p_action, "A-ACCEPT")]
            shared_hash = _hash_report(accept_raw.get("proposer"))
            accept = materialise(accept_raw)
            candidates = []
            for action in ACTIVE_ACTIONS:
                raw = indexed[(claim, p_action, action)]
                if _hash_report(raw.get("proposer")) != shared_hash:
                    raise ValueError(f"P report changed across A actions for {claim}|{p_action}")
                row = materialise(raw)
                adversary = row.get("adversary") or {}
                candidates.append(Candidate(
                    action=action,
                    row=row,
                    features=candidate_features(row),
                    contribution=float(row["payoffs"]["features"]["realised_contribution"]),
                    direct_contribution=float(row["payoffs"]["features"]["direct_contribution"]),
                    valid_change=bool(
                        adversary.get("parsed_ok")
                        and adversary.get("protocol_valid")
                        and str(adversary.get("action", "NO_CHANGE")) != "NO_CHANGE"
                    ),
                ))
            contexts.append(Context(
                claim_key=claim,
                p_action=p_action,
                accept_row=accept,
                p_task_value=float(accept["payoffs"]["features"]["p_task_value"]),
                p_features=p_features(accept),
                candidates=candidates,
            ))
    return contexts


def _fit_models(contexts: Sequence[Context]):
    candidates = [candidate for context in contexts for candidate in context.candidates]
    opportunity = RidgeValueModel.fit(
        [context.p_features for context in contexts],
        [float(context.opportunity) for context in contexts],
        alpha=RIDGE_ALPHA,
    )
    benefit = RidgeValueModel.fit(
        [candidate.features for candidate in candidates],
        [candidate.contribution for candidate in candidates],
        alpha=RIDGE_ALPHA,
    )
    harm = RidgeValueModel.fit(
        [candidate.features for candidate in candidates],
        [float(candidate.contribution < -EPS) for candidate in candidates],
        alpha=RIDGE_ALPHA,
    )
    return opportunity, benefit, harm


def _predict(contexts, models):
    opportunity, benefit, harm = models
    result = {}
    for context in contexts:
        result[context.context_id] = {
            "opportunity": opportunity.predict_one(context.p_features),
            "candidates": {
                candidate.action: {
                    "benefit": benefit.predict_one(candidate.features),
                    "harm": min(1.0, max(0.0, harm.predict_one(candidate.features))),
                }
                for candidate in context.candidates
            },
        }
    return result


def grouped_oof_predictions(contexts, folds, seed):
    fold_map = _balanced_folds([context.claim_key for context in contexts], folds, seed)
    predictions = {}
    for fold in sorted(set(fold_map.values())):
        train = [context for context in contexts if fold_map[context.claim_key] != fold]
        held = [context for context in contexts if fold_map[context.claim_key] == fold]
        predictions.update(_predict(held, _fit_models(train)))
    return predictions, fold_map


def _select_candidate(context, prediction, opportunity_threshold, margin, harm_limit):
    if prediction["opportunity"] <= opportunity_threshold:
        return None
    eligible = []
    for candidate in context.candidates:
        estimate = prediction["candidates"][candidate.action]
        if (
            candidate.valid_change
            and estimate["benefit"] > margin
            and estimate["harm"] <= harm_limit
        ):
            eligible.append((estimate["benefit"], -estimate["harm"], candidate.action, candidate))
    return max(eligible, default=(0.0, 0.0, "P", None))[-1]


def selection_rows(contexts, predictions, opportunity_threshold, margin, harm_limit):
    rows = []
    for context in contexts:
        estimate = predictions[context.context_id]
        candidate = _select_candidate(
            context, estimate, opportunity_threshold, margin, harm_limit
        )
        if candidate is None:
            report = context.accept_row["role_metrics"]["proposer"]
            contribution = 0.0
            source, action = "P", "A-ACCEPT"
        else:
            report = candidate.row["outcome"]["final"]
            contribution = candidate.contribution
            source = candidate.row["outcome"]["public"]["label_source"]
            action = candidate.action
        rows.append({
            "claim_key": context.claim_key,
            "p_action": context.p_action,
            "action": action,
            "source": source,
            "selected_active_candidate": candidate is not None,
            "contribution": contribution,
            "direct_contribution": candidate.direct_contribution if candidate else 0.0,
            "p_task_value": context.p_task_value,
            "selected_task_value": context.p_task_value + contribution,
            "report": dict(report),
            "true_label": int(context.accept_row["offline_gold"]["true_label"]),
            "opportunity_score": float(estimate["opportunity"]),
            "candidate_prediction": (
                dict(estimate["candidates"][candidate.action]) if candidate else None
            ),
        })
    return rows


def same_p_rows(contexts):
    return selection_rows(
        contexts,
        {context.context_id: {
            "opportunity": -1.0,
            "candidates": {
                candidate.action: {"benefit": -1.0, "harm": 0.0}
                for candidate in context.candidates
            },
        } for context in contexts},
        0.0, 0.0, 0.0,
    )


def evaluate(rows):
    rows = list(rows)
    gold = [int(row["true_label"]) for row in rows]
    pred = [int(row["report"].get("label", -1)) for row in rows]
    active = [row for row in rows if row["selected_active_candidate"]]
    harmful = [row for row in active if row["contribution"] < -EPS]
    beneficial = [row for row in active if row["contribution"] > EPS]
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
        "active_candidates": len(active),
        "active_rate": len(active) / len(rows) if rows else 0.0,
        "beneficial": len(beneficial),
        "harmful": len(harmful),
        "unchanged": len(active) - len(beneficial) - len(harmful),
        "beneficial_precision": len(beneficial) / len(active) if active else 0.0,
        "harmful_switch_rate": len(harmful) / len(active) if active else 0.0,
        "action_counts": dict(Counter(row["action"] for row in rows)),
        "source_counts": dict(Counter(row["source"] for row in rows)),
    }


def _safe(metrics, baseline):
    return bool(
        metrics["accuracy"] >= baseline["accuracy"] - MAX_ACCURACY_LOSS
        and metrics["macro_f1"] >= baseline["macro_f1"] - MAX_MACRO_F1_LOSS
        and metrics["fever_joint"] >= baseline["fever_joint"] - MAX_FEVER_LOSS
        and metrics["harmful_switch_rate"] <= MAX_HARMFUL_SWITCH_RATE + EPS
    )


def select_configuration(contexts, predictions, two_stage: bool):
    baseline = evaluate(same_p_rows(contexts))
    opportunity_values = OPPORTUNITY_THRESHOLDS if two_stage else (-1.0e9,)
    candidates = []
    for opportunity, margin, harm_limit in itertools.product(
        opportunity_values, BENEFIT_MARGINS, HARM_LIMITS
    ):
        rows = selection_rows(contexts, predictions, opportunity, margin, harm_limit)
        metrics = evaluate(rows)
        safe = _safe(metrics, baseline)
        rank = (
            float(safe),
            metrics["mean_gain_over_same_p"],
            -metrics["harmful"],
            metrics["beneficial_precision"],
            -metrics["active_candidates"],
        )
        candidates.append((rank, opportunity, margin, harm_limit, metrics))
    safe = [value for value in candidates if value[0][0] == 1.0]
    selected = max(safe or candidates, key=lambda value: value[0])
    return {
        "opportunity_threshold": selected[1],
        "benefit_margin": selected[2],
        "harm_limit": selected[3],
    }, selected[4]


def _apply(contexts, predictions, config):
    return selection_rows(
        contexts,
        predictions,
        config["opportunity_threshold"],
        config["benefit_margin"],
        config["harm_limit"],
    )


def _bootstrap(rows, seed, samples=5000):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["claim_key"])].append(float(row["contribution"]))
    values = [_mean(grouped[key]) for key in sorted(grouped)]
    rng = random.Random(seed)
    boot = sorted(_mean(rng.choice(values) for _ in values) for _ in range(samples))
    return {
        "unit": "claim (both P actions resampled together)",
        "observed_mean_gain": _mean(values),
        "bootstrap_95_ci": [boot[int(samples * .025)], boot[int(samples * .975) - 1]],
        "bootstrap_probability_positive": _mean(value > 0.0 for value in boot),
        "samples": samples,
    }


def oracle_rows(contexts, direct=False):
    rows = []
    for context in contexts:
        valid = [candidate for candidate in context.candidates if candidate.valid_change]
        key = (lambda candidate: candidate.direct_contribution) if direct else (lambda candidate: candidate.contribution)
        candidate = max(valid, key=lambda value: (key(value), value.action), default=None)
        if candidate is None or key(candidate) <= EPS:
            selected = None
        else:
            selected = candidate
        if selected is None:
            report = context.accept_row["role_metrics"]["proposer"]
            contribution, action, source = 0.0, "A-ACCEPT", "P"
        elif direct:
            report = selected.row["role_metrics"]["direct_adversary"]
            contribution, action, source = selected.direct_contribution, selected.action, "A-DIRECT"
        else:
            report = selected.row["outcome"]["final"]
            contribution, action = selected.contribution, selected.action
            source = selected.row["outcome"]["public"]["label_source"]
        rows.append({
            "claim_key": context.claim_key,
            "p_action": context.p_action,
            "action": action,
            "source": source,
            "selected_active_candidate": selected is not None,
            "contribution": contribution,
            "direct_contribution": selected.direct_contribution if selected else 0.0,
            "p_task_value": context.p_task_value,
            "selected_task_value": context.p_task_value + contribution,
            "report": dict(report),
            "true_label": int(context.accept_row["offline_gold"]["true_label"]),
        })
    return rows


def _opportunity_diagnostics(contexts, predictions):
    positives = [predictions[c.context_id]["opportunity"] for c in contexts if c.opportunity]
    negatives = [predictions[c.context_id]["opportunity"] for c in contexts if not c.opportunity]
    pairs = len(positives) * len(negatives)
    auc = None if not pairs else sum(
        float(p > n) + .5 * float(p == n) for p in positives for n in negatives
    ) / pairs
    return {
        "contexts": len(contexts),
        "opportunity_contexts": len(positives),
        "prevalence": len(positives) / len(contexts) if contexts else 0.0,
        "oof_auc": auc,
        "mean_score_on_opportunity": _mean(positives),
        "mean_score_without_opportunity": _mean(negatives),
    }


def run(train_raw, valid_raw, folds=FOLDS, seed=SEED):
    train = build_contexts(train_raw)
    valid = build_contexts(valid_raw)
    train_claims = {context.claim_key for context in train}
    valid_claims = {context.claim_key for context in valid}
    if train_claims & valid_claims:
        raise ValueError("train/validation claim overlap")

    train_oof_predictions, fold_map = grouped_oof_predictions(train, folds, seed)
    fitted = _fit_models(train)
    valid_predictions = _predict(valid, fitted)

    one_config, one_train_metrics = select_configuration(train, train_oof_predictions, False)
    two_config, two_train_metrics = select_configuration(train, train_oof_predictions, True)
    one_valid_rows = _apply(valid, valid_predictions, one_config)
    two_valid_rows = _apply(valid, valid_predictions, two_config)

    same_train = evaluate(same_p_rows(train))
    same_valid = evaluate(same_p_rows(valid))
    one_valid = evaluate(one_valid_rows)
    two_valid = evaluate(two_valid_rows)
    two_bootstrap = _bootstrap(two_valid_rows, seed)
    checks = {
        "train_oof_gain_positive": two_train_metrics["mean_gain_over_same_p"] > EPS,
        "train_oof_safe": _safe(two_train_metrics, same_train),
        "validation_gain_positive": two_valid["mean_gain_over_same_p"] > EPS,
        "validation_accuracy_safe": two_valid["accuracy"] >= same_valid["accuracy"] - MAX_ACCURACY_LOSS,
        "validation_macro_f1_safe": two_valid["macro_f1"] >= same_valid["macro_f1"] - MAX_MACRO_F1_LOSS,
        "validation_fever_safe": two_valid["fever_joint"] >= same_valid["fever_joint"] - MAX_FEVER_LOSS,
        "validation_harm_bounded": two_valid["harmful_switch_rate"] <= MAX_HARMFUL_SWITCH_RATE,
        "validation_not_all_accept": two_valid["active_candidates"] > 0,
        "bootstrap_lower_bound_nonnegative": two_bootstrap["bootstrap_95_ci"][0] >= 0.0,
    }
    summary = {
        "schema_version": "v15.3-two-stage-selector-1",
        "diagnostic_only": True,
        "test_set_used": False,
        "deployment_information_boundary": {
            "stage_1": "claim, evidence pool, and P report only",
            "stage_2": "P and A candidate reports; no Judge output and no gold",
            "stage_3": "one fixed Judge arbitrates only the selected candidate",
            "gold": "training targets and post-selection metrics only",
        },
        "data": {
            "train_claims": len(train_claims),
            "train_contexts": len(train),
            "validation_claims": len(valid_claims),
            "validation_contexts": len(valid),
            "grouped_folds": len(set(fold_map.values())),
        },
        "opportunity_model": {
            "train_oof": _opportunity_diagnostics(train, train_oof_predictions),
            "validation_posthoc": _opportunity_diagnostics(valid, valid_predictions),
        },
        "same_p": {"train": same_train, "validation": same_valid},
        "one_stage": {
            "frozen_configuration": one_config,
            "train_oof": one_train_metrics,
            "validation": one_valid,
            "validation_bootstrap": _bootstrap(one_valid_rows, seed + 1),
        },
        "two_stage": {
            "frozen_configuration": two_config,
            "train_oof": two_train_metrics,
            "validation": two_valid,
            "validation_bootstrap": two_bootstrap,
        },
        "oracles": {
            "validation_final_after_judge": evaluate(oracle_rows(valid, direct=False)),
            "validation_direct_before_judge": evaluate(oracle_rows(valid, direct=True)),
        },
        "readiness_checks": checks,
        "ready_for_test_candidate": all(checks.values()),
        "interpretation": (
            "The clean validation result tests whether separating rare opportunity detection from "
            "candidate ranking improves deployable selection. Oracle rows remain post-hoc upper bounds."
        ),
    }
    return summary, two_valid_rows


def main():
    args = parse_args()
    train_raw, valid_raw = load_jsonl(args.train), load_jsonl(args.valid)
    if not train_raw or not valid_raw:
        raise SystemExit("Missing V15 train_game.jsonl or valid_game.jsonl")
    summary, rows = run(train_raw, valid_raw, args.folds, args.seed)
    write_json(args.output, summary)
    write_json(args.records_output, rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
