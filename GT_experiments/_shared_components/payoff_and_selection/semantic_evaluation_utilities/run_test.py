"""Apply the frozen, validation-approved V8.6 policy to 200 test claims."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel
from game_theory_experiments_v8_3_causal_audit.audit import aggregate, proposer_result
from game_theory_experiments_v8_6_semantic_edits.fit_policy import (
    evaluate_policy, load_semantic_cache, predictions_for_groups,
)

from . import SCHEMA_VERSION
from .build_test_embeddings import test_groups
from .config import (
    RESULT_DIR, SOURCE_POLICY, SOURCE_TEST, TEST_EMBEDDINGS, TEST_SHARDS,
)


METRIC_KEYS = (
    "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
    "evidence_f1", "fever_joint",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-test", default=str(SOURCE_TEST / "rollouts"))
    parser.add_argument("--policy", default=str(SOURCE_POLICY))
    parser.add_argument("--embeddings", default=str(TEST_EMBEDDINGS))
    parser.add_argument("--result-dir", default=str(RESULT_DIR))
    parser.add_argument("--num-shards", type=int, default=TEST_SHARDS)
    return parser.parse_args()


def _delta(left, right):
    return {key: left[key] - right[key] for key in METRIC_KEYS}


def _subset(game, keys):
    return {index: cells for index, cells in game.items() if cells["A-ACCEPT"]["claim_key"] in keys}


def main():
    args = parse_args()
    policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    if not policy.get("ready_for_test") or not policy.get("selection_enabled"):
        raise RuntimeError("V8.6 policy did not pass its frozen OOF/validation gate")
    game = test_groups(args.source_test, args.num_shards)
    cache = load_semantic_cache(args.embeddings)
    model = ActionValueModel.from_dict(policy["model"])
    predictions = predictions_for_groups(game, cache, model=model)
    dynamic, traces = evaluate_policy(
        game, predictions,
        float(policy["add_threshold"]), float(policy["remove_threshold"]),
    )
    p_only = aggregate([
        proposer_result(cells["A-ACCEPT"]) for cells in game.values()
    ])
    excluded = set(policy.get("train_claim_keys", [])) | set(policy.get("valid_claim_keys", []))
    clean_keys = {
        cells["A-ACCEPT"]["claim_key"] for cells in game.values()
        if cells["A-ACCEPT"]["claim_key"] not in excluded
    }
    clean_game = _subset(game, clean_keys)
    clean_predictions = {index: predictions[index] for index in clean_game}
    clean_dynamic, clean_traces = evaluate_policy(
        clean_game, clean_predictions,
        float(policy["add_threshold"]), float(policy["remove_threshold"]),
    )
    clean_p = aggregate([
        proposer_result(cells["A-ACCEPT"]) for cells in clean_game.values()
    ])
    summary = {
        "schema_version": SCHEMA_VERSION,
        "policy_frozen_before_test": True,
        "oof_and_validation_gate_passed": True,
        "stagewise_diagnostic_because_test_aggregates_were_previously_inspected": True,
        "gold_hidden_from_embeddings_features_and_selection": True,
        "reused_test_proposer_reports": True,
        "no_new_generation_calls": True,
        "full_test": dynamic,
        "full_same_p_only": p_only,
        "full_minus_p_only": _delta(dynamic, p_only),
        "clean_test_excluding_train_valid_overlap": clean_dynamic,
        "clean_same_p_only": clean_p,
        "clean_minus_p_only": _delta(clean_dynamic, clean_p),
        "overlap_claims_removed": len(game) - len(clean_game),
        "full_action_counts": dict(Counter(row["action"] for row in traces)),
        "clean_action_counts": dict(Counter(row["action"] for row in clean_traces)),
    }
    output = Path(args.result_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "v8_6_200_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with (output / "v8_6_200_traces.json").open("w", encoding="utf-8") as handle:
        json.dump(traces, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
