"""Linear role-specific and shared payoffs for independent debate."""

from __future__ import annotations

from dataclasses import asdict

from game_theory_experiments_v2.metrics import evidence_prf_best_set, fever_correct

from .config import PAYOFFS


def _metrics(label, evidence, true_label, gold_sets):
    evidence = sorted(set(int(value) for value in evidence))
    precision, recall, f1 = evidence_prf_best_set(evidence, gold_sets)
    def clean(value):
        return 0.0 if value != value else float(value)
    return {
        "label": int(label), "evidence": evidence,
        "evidence_precision": clean(precision),
        "evidence_recall": clean(recall), "evidence_f1": clean(f1),
        "fever_ok": bool(fever_correct(int(label), int(true_label), evidence, gold_sets)),
    }


def materialise(record, weights=PAYOFFS):
    output = dict(record)
    gold_sets = [set(values) for values in record["gold_evidence_sets"]]
    true = int(record["true_label"])
    p = record["proposer"]
    a = record["adversary"]
    rebuttal = record.get("rebuttal")
    judge = record["judge"]
    p_candidate = rebuttal if rebuttal and rebuttal.get("parsed_ok") else p
    if judge.get("parsed_ok") and judge.get("citations_valid"):
        final = _metrics(judge["label"], judge["evidence"], true, gold_sets)
        final.update({
            "label_source": judge["winner"],
            "evidence_source": judge["evidence_action"],
            "reason": judge.get("reason", ""), "parsed_ok": True,
        })
    else:
        final = _metrics(p_candidate.get("label", -1), p_candidate.get("evidence", []), true, gold_sets)
        final.update({
            "label_source": "P-FALLBACK", "evidence_source": "P-FALLBACK",
            "reason": p_candidate.get("reason", ""), "parsed_ok": p_candidate.get("label") in {0, 1, 2},
        })
    pm = _metrics(p.get("label", -1), p.get("evidence", []), true, gold_sets)
    am = _metrics(a.get("label", -1), a.get("evidence", []), true, gold_sets)
    p_correct = float(pm["label"] == true)
    a_correct = float(am["label"] == true)
    final_correct = float(final["label"] == true)
    disagree = pm["label"] != am["label"]
    valid_correction = float(disagree and not p_correct and a_correct)
    baseless = float(disagree and p_correct and not a_correct)
    missed = float(not p_correct and not a_correct)
    correct_agreement = float(not disagree and p_correct and a_correct)
    roles = [record.get("scout", {}), p, a, rebuttal or {}, judge]
    total_tokens = sum(int(role.get("prompt_tokens", 0)) + int(role.get("generated_tokens", 0)) for role in roles)
    cost = min(1.0, total_tokens / 6000.0)
    p_local = (
        weights.p_label_correct * p_correct
        + weights.p_evidence_precision * pm["evidence_precision"]
        + weights.p_evidence_recall * pm["evidence_recall"]
        + weights.p_fever * float(pm["fever_ok"])
        - weights.p_cost * cost
    )
    a_local = (
        weights.a_valid_correction * valid_correction
        + weights.a_correct_independent_agreement * correct_agreement
        - weights.a_baseless_disagreement * baseless
        - weights.a_missed_p_error * missed
        + weights.a_evidence_precision * am["evidence_precision"]
        + weights.a_evidence_recall * am["evidence_recall"]
        - weights.a_cost * cost
    )
    shared = (
        weights.shared_label_correct * final_correct
        + weights.shared_evidence_precision * final["evidence_precision"]
        + weights.shared_evidence_recall * final["evidence_recall"]
        + weights.shared_fever * float(final["fever_ok"])
        - weights.shared_cost * cost
    )
    output["outcome"] = {
        "final": final, "fever_ok": final["fever_ok"],
        "total_tokens": total_tokens,
        "events": {
            "label_disagreement": disagree,
            "rebuttal_called": rebuttal is not None,
            "valid_correction_opportunity": bool(valid_correction),
            "baseless_adversary_disagreement": bool(baseless),
            "both_wrong": bool(missed),
            "judge_parse_failure": not bool(judge.get("parsed_ok")),
        },
    }
    output["role_metrics"] = {"proposer": pm, "adversary": am}
    output["payoffs"] = {
        "weights": asdict(weights), "p_local": p_local, "a_local": a_local,
        "shared": shared, "proposer_utility": p_local + shared,
        "adversary_utility": a_local + shared,
        "joint_utility": (p_local + a_local) / 2.0 + shared,
    }
    return output
