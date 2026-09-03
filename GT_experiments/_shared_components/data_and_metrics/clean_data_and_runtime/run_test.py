"""Run the frozen V6.1 robust sequential policy on an untouched test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiagent import common
from game_theory_experiments_v2.metrics import role_evidence_metrics

from .config import ARTIFACT_DIR, DEFAULT_BUDGETS, REPO_ROOT, RESULTS_DIR
from .collect_game import claim_key
from .evidence_views import adversary_view, proposer_view, union_view
from .features import claim_features, proposer_features
from .fit_policy import _a_values, _choose_a
from .learning import ActionValueModel, BeliefModel, choose_max, softmax
from .metrics import evaluate, evaluate_proposer
from .parsing import synthetic_accept
from .payoffs import materialise
from .runtime import (
    append_jsonl,
    generate_adversary,
    generate_arbiter,
    generate_proposer,
    split_path,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--tag", default="v6_1")
    parser.add_argument("--force", action="store_true", help="Run even if the validation gate failed")
    return parser.parse_args()


def _small_view(view):
    return {key: value for key, value in view.items() if key != "numbered_text"}


def main():
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    policy = json.loads((artifact_dir / "policy.json").read_text(encoding="utf-8"))
    if not policy["ready_for_test"] and not args.force:
        raise RuntimeError(
            "V6.1 validation safety gate failed. Inspect selection_summary.json; "
            "use --force only for a diagnostic test, not a confirmatory result."
        )
    belief_model = BeliefModel.from_dict(policy["belief_model"])
    p_model = ActionValueModel.from_dict(policy["proposer_q_model"])
    a_model = ActionValueModel.from_dict(policy["adversary_q_model"])
    rows = common.load_test_data(str(split_path(REPO_ROOT, "test")))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path = output_dir / f"{args.tag}_test_records.jsonl"
    if record_path.exists():
        raise FileExistsError(f"Refusing to overwrite {record_path}; change --tag")
    model, tokenizer = common.load_model(args.model)
    selected = []
    for index, row in enumerate(rows):
        p_view = proposer_view(row["statement"], row["numbered_ruling"])
        initial = claim_features(row["statement"], row["numbered_ruling"], p_view)
        p_values = p_model.predict(initial)
        p_action = choose_max(p_values)
        proposer = generate_proposer(model, tokenizer, row, p_view, p_action, DEFAULT_BUDGETS.proposer)
        proposer.update(role_evidence_metrics(proposer, row["gold_sets"], row["kept_indices"]))
        a_view = adversary_view(row["statement"], row["numbered_ruling"], proposer)
        belief_inputs = proposer_features(row["statement"], row["numbered_ruling"], p_view, a_view, proposer, 0.5)
        error_belief = belief_model.predict(belief_inputs)
        a_inputs = proposer_features(row["statement"], row["numbered_ruling"], p_view, a_view, proposer, error_belief)
        a_values = _a_values(a_model, a_inputs)
        a_action = _choose_a(a_values)
        if a_action == "A-ACCEPT":
            adversary = synthetic_accept(proposer)
            arbiter = None
            public_union = union_view(row["numbered_ruling"], p_view, a_view)
        else:
            adversary = generate_adversary(
                model, tokenizer, row, a_view, a_action, proposer, DEFAULT_BUDGETS.adversary
            )
            public_union = union_view(row["numbered_ruling"], p_view, a_view)
            arbiter = generate_arbiter(
                model, tokenizer, row, public_union, proposer, adversary, DEFAULT_BUDGETS.arbiter
            )
        adversary.update(role_evidence_metrics(adversary, row["gold_sets"], row["kept_indices"]))
        if arbiter is not None:
            arbiter.update(role_evidence_metrics(arbiter, row["gold_sets"], row["kept_indices"]))
        record = materialise({
            "schema_version": "6.1",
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
            "p_view": _small_view(p_view),
            "a_view": _small_view(a_view),
            "public_union": _small_view(public_union),
            "proposer": proposer,
            "adversary": adversary,
            "arbiter": arbiter,
            "model": args.model,
            "policy_trace": {
                "p_values": p_values,
                "p_probabilities": softmax(p_values, policy["qre_temperature_p"]),
                "p_error_belief": error_belief,
                "a_values": a_values,
                "a_probabilities": softmax(a_values, policy["qre_temperature_a"]),
            },
        })
        selected.append(record)
        append_jsonl(record_path, record)
        print(
            f"{index + 1}/{len(rows)} P={p_action} belief={error_belief:.3f} "
            f"A={a_action} source={record['outcome']['final']['source']}",
            flush=True,
        )
    excluded = set(policy.get("train_claim_keys", [])) | set(policy.get("valid_claim_keys", []))
    clean = [row for row in selected if row["claim_key"] not in excluded]
    full_metrics = evaluate(selected)
    full_p_only = evaluate_proposer(selected)
    clean_metrics = evaluate(clean)
    clean_p_only = evaluate_proposer(clean)
    headline = ("accuracy", "macro_f1", "evidence_f1", "fever_joint")
    summary = {
        "schema_version": "6.1",
        "split": "test",
        "policy_was_frozen_before_test": True,
        "validation_gate_passed": policy["ready_for_test"],
        "forced_diagnostic_run": bool(args.force and not policy["ready_for_test"]),
        "full_test": full_metrics,
        "full_dynamic_p_only": full_p_only,
        "full_dynamic_minus_p_only": {
            key: full_metrics[key] - full_p_only[key] for key in headline
        },
        "clean_test_excluding_train_valid_claim_overlap": clean_metrics,
        "clean_dynamic_p_only": clean_p_only,
        "clean_dynamic_minus_p_only": {
            key: clean_metrics[key] - clean_p_only[key] for key in headline
        },
        "overlap_claims_removed": len(selected) - len(clean),
        "records": str(record_path),
    }
    write_json(output_dir / f"{args.tag}_test_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
