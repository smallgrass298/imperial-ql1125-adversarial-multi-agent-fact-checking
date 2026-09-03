"""Run a frozen validation-approved V8 policy on test claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiagent import common
from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v6_1.evidence_views import proposer_view
from game_theory_experiments_v6_1.learning import ActionValueModel, BeliefModel, softmax
from game_theory_experiments_v7.collect_game import claim_key
from game_theory_experiments_v7.runtime import generate_proposer

from .config import ARTIFACT_DIR, DEFAULT_BUDGETS, P_ACTION, QRE_TEMPERATURE, REPO_ROOT, RESULTS_DIR
from .features import audit_features
from .fit_policy import choose_action, posterior_types, predict_actions
from .metrics import evaluate, evaluate_proposer
from .parsing import synthetic_accept
from .payoffs import materialise
from .runtime import append_jsonl, generate_adversary, generate_arbiter, load_jsonl, split_path, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--tag", default="v8")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    policy = json.loads((Path(args.artifact_dir) / "policy.json").read_text(encoding="utf-8"))
    if not policy["ready_for_test"] and not args.force:
        raise RuntimeError("V8 validation gate failed; --force is diagnostic only")
    beliefs = {key: BeliefModel.from_dict(value) for key, value in policy["belief_models"].items()}
    value_model = ActionValueModel.from_dict(policy["a_value_model"])
    validity_model = ActionValueModel.from_dict(policy["a_validity_model"])
    rows = common.load_test_data(str(split_path(REPO_ROOT, "test")))
    if args.max_samples is not None:
        rows = rows[:args.max_samples]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path = output_dir / f"{args.tag}_test_records.jsonl"
    completed = {int(row["index"]): row for row in load_jsonl(record_path)}
    model = tokenizer = None
    if len(completed) < len(rows):
        model, tokenizer = common.load_model(args.model)
    for index, row in enumerate(rows):
        if index in completed:
            continue
        board = proposer_view(row["statement"], row["numbered_ruling"], limit=0)
        proposer = generate_proposer(model, tokenizer, row, board, P_ACTION, DEFAULT_BUDGETS.proposer)
        proposer.update(role_evidence_metrics(proposer, row["gold_sets"], row["kept_indices"]))
        representative = {
            "statement": row["statement"], "numbered_ruling": row["numbered_ruling"],
            "p_view": {key: value for key, value in board.items() if key != "numbered_text"},
            "a_view": {key: value for key, value in board.items() if key != "numbered_text"},
            "proposer": proposer,
        }
        base = audit_features(representative, .5, .5, .5)
        belief_values = (
            beliefs["label_error"].predict(base), beliefs["missing_evidence"].predict(base),
            beliefs["noisy_evidence"].predict(base),
        )
        features = audit_features(representative, *belief_values)
        values, validity = predict_actions(
            value_model, validity_model, features, policy["type_payoff_table"], posterior_types(*belief_values)
        )
        action = choose_action(values, validity, policy["gain_threshold"], policy["validity_threshold"], policy["a_enabled"])
        if action == "A-ACCEPT":
            adversary, arbiter = synthetic_accept(proposer), None
        else:
            adversary = generate_adversary(model, tokenizer, row, board, action, proposer, DEFAULT_BUDGETS.adversary)
            arbiter = None
            if adversary.get("audit_decision") == "PROPOSE" and adversary.get("protocol_valid"):
                arbiter = generate_arbiter(model, tokenizer, row, board, action, proposer, adversary, DEFAULT_BUDGETS.arbiter)
        record = materialise({
            "schema_version": "8.0", "rollout_id": f"v8:test:{index}:{action}",
            "split": "test", "index": index, "claim_key": claim_key(row["statement"]),
            "article_id": row["article_id"], "statement": row["statement"],
            "numbered_ruling": row["numbered_ruling"], "true_label": row["label"],
            "gold_evidence_sets": [sorted(value) for value in row["gold_sets"]],
            "visible_evidence_indices": sorted(row["kept_indices"]),
            "p_action": P_ACTION, "a_action": action,
            "p_view": representative["p_view"], "a_view": representative["a_view"],
            "proposer": proposer, "adversary": adversary, "arbiter": arbiter, "model": args.model,
            "policy_trace": {"beliefs": belief_values, "values": values, "validity": validity, "qre": softmax(values, QRE_TEMPERATURE)},
        })
        append_jsonl(record_path, record)
        completed[index] = record
        print(f"{index+1}/{len(rows)} A={action} source={record['outcome']['events']['source']}", flush=True)
    selected = [completed[index] for index in sorted(completed)]
    excluded = set(policy.get("train_claim_keys", [])) | set(policy.get("valid_claim_keys", []))
    clean = [row for row in selected if row["claim_key"] not in excluded]
    summary = {
        "schema_version": "8.0", "policy_frozen_before_test": True,
        "validation_gate_passed": bool(policy["ready_for_test"]),
        "forced_diagnostic_run": bool(args.force and not policy["ready_for_test"]),
        "full_test": evaluate(selected), "full_same_P_only": evaluate_proposer(selected),
        "clean_test_excluding_overlap": evaluate(clean), "clean_same_P_only": evaluate_proposer(clean),
        "overlap_claims_removed": len(selected)-len(clean), "records": str(record_path),
    }
    write_json(output_dir / f"{args.tag}_test_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

