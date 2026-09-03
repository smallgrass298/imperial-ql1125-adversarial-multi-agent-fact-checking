"""Run a frozen, validation-approved V7 policy on test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiagent import common
from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v6_1.evidence_views import adversary_view, proposer_view, union_view
from game_theory_experiments_v6_1.learning import ActionValueModel, BeliefModel, choose_max, softmax

from .config import ARTIFACT_DIR, DEFAULT_BUDGETS, REPO_ROOT, RESULTS_DIR
from .collect_game import claim_key
from .features import claim_features, proposer_features
from .fit_policy import _a_response, _posterior_types
from .metrics import evaluate, evaluate_proposer
from .parsing import synthetic_accept
from .payoffs import materialise
from .runtime import (
    append_jsonl, generate_adversary, generate_arbiter, generate_proposer,
    load_jsonl, split_path, write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--tag", default="v7")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _small(view):
    return {key: value for key, value in view.items() if key != "numbered_text"}


def _base_features(row, p_view, a_view, proposer):
    return proposer_features(
        row["statement"], row["numbered_ruling"], p_view, a_view, proposer, 0.5, 0.5
    )


def main():
    args = parse_args()
    policy = json.loads((Path(args.artifact_dir) / "policy.json").read_text(encoding="utf-8"))
    if not policy["ready_for_test"] and not args.force:
        raise RuntimeError(
            "V7 validation safety gate failed. Do not run confirmatory test. "
            "--force is diagnostic only."
        )
    label_model = BeliefModel.from_dict(policy["label_error_belief_model"])
    evidence_model = BeliefModel.from_dict(policy["evidence_error_belief_model"])
    p_model = ActionValueModel.from_dict(policy["proposer_q_model"])
    a_model = ActionValueModel.from_dict(policy["adversary_contribution_model"])
    validity_model = ActionValueModel.from_dict(policy["adversary_protocol_model"])
    type_table = policy["type_payoff_table"]
    rows = common.load_test_data(str(split_path(REPO_ROOT, "test")))
    if args.max_samples is not None:
        rows = rows[:args.max_samples]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path = output_dir / f"{args.tag}_test_records.jsonl"
    existing = load_jsonl(record_path)
    completed = {int(row["index"]): row for row in existing}
    selected = list(existing)
    model = tokenizer = None
    if len(completed) < len(rows):
        model, tokenizer = common.load_model(args.model)
    for index, row in enumerate(rows):
        if index in completed:
            continue
        p_view = proposer_view(row["statement"], row["numbered_ruling"])
        initial = claim_features(row["statement"], row["numbered_ruling"], p_view)
        p_values = p_model.predict(initial)
        p_action = choose_max(p_values)
        proposer = generate_proposer(model, tokenizer, row, p_view, p_action, DEFAULT_BUDGETS.proposer)
        proposer.update(role_evidence_metrics(proposer, row["gold_sets"], row["kept_indices"]))
        a_view = adversary_view(row["statement"], row["numbered_ruling"], proposer)
        base = _base_features(row, p_view, a_view, proposer)
        label_belief = label_model.predict(base)
        evidence_belief = evidence_model.predict(base)
        post = proposer_features(
            row["statement"], row["numbered_ruling"], p_view, a_view, proposer,
            label_belief, evidence_belief,
        )
        a_response = _a_response(
            a_model, validity_model, post, type_table,
            _posterior_types(label_belief, evidence_belief), p_action,
        )
        a_action = a_response["selected"]
        public = union_view(row["numbered_ruling"], p_view, a_view)
        if a_action == "A-ACCEPT":
            adversary = synthetic_accept(proposer)
            arbiter = None
        else:
            adversary = generate_adversary(
                model, tokenizer, row, a_view, a_action, proposer, DEFAULT_BUDGETS.adversary
            )
            arbiter = generate_arbiter(
                model, tokenizer, row, public, proposer, adversary, DEFAULT_BUDGETS.arbiter
            )
        adversary.update(role_evidence_metrics(adversary, row["gold_sets"], row["kept_indices"]))
        if arbiter is not None:
            arbiter.update(role_evidence_metrics(arbiter, row["gold_sets"], row["kept_indices"]))
        record = materialise({
            "schema_version": "7.0",
            "split": "test",
            "index": index,
            "claim_key": claim_key(row["statement"]),
            "article_id": row["article_id"],
            "statement": row["statement"],
            "numbered_ruling": row["numbered_ruling"],
            "true_label": row["label"],
            "gold_evidence_sets": [sorted(value) for value in row["gold_sets"]],
            "visible_evidence_indices": sorted(row["kept_indices"]),
            "p_action": p_action,
            "a_action": a_action,
            "p_view": _small(p_view),
            "a_view": _small(a_view),
            "public_union": _small(public),
            "proposer": proposer,
            "adversary": adversary,
            "arbiter": arbiter,
            "model": args.model,
            "policy_trace": {
                "p_values": p_values,
                "p_probabilities": softmax(p_values, policy["qre_temperature_p"]),
                "p_label_error_belief": label_belief,
                "p_evidence_error_belief": evidence_belief,
                "a_response": a_response,
            },
        })
        append_jsonl(record_path, record)
        selected.append(record)
        print(
            f"{index + 1}/{len(rows)} P={p_action} "
            f"belief(label={label_belief:.3f},evidence={evidence_belief:.3f}) "
            f"A={a_action} label_source={record['outcome']['final']['label_source']} "
            f"evidence_source={record['outcome']['final']['evidence_source']}",
            flush=True,
        )
    selected = sorted(selected, key=lambda value: int(value["index"]))
    excluded = set(policy.get("train_claim_keys", [])) | set(policy.get("valid_claim_keys", []))
    clean = [row for row in selected if row["claim_key"] not in excluded]
    full, full_p = evaluate(selected), evaluate_proposer(selected)
    clean_metrics, clean_p = evaluate(clean), evaluate_proposer(clean)
    headline = ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
    summary = {
        "schema_version": "7.0",
        "split": "test",
        "policy_was_frozen_before_test": True,
        "validation_gate_passed": bool(policy["ready_for_test"]),
        "forced_diagnostic_run": bool(args.force and not policy["ready_for_test"]),
        "full_test": full,
        "full_same_p_only": full_p,
        "full_minus_p_only": {key: full[key] - full_p[key] for key in headline},
        "clean_test_excluding_train_valid_overlap": clean_metrics,
        "clean_same_p_only": clean_p,
        "clean_minus_p_only": {key: clean_metrics[key] - clean_p[key] for key in headline},
        "overlap_claims_removed": len(selected) - len(clean),
        "records": str(record_path),
    }
    write_json(output_dir / f"{args.tag}_test_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

