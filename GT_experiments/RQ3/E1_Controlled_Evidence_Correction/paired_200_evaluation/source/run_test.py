"""Apply the frozen V8.8 policy without any new generation or tuning."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from game_theory_experiments_v6_1.learning import ActionValueModel
from game_theory_experiments_v8_3_causal_audit.audit import aggregate, proposer_result
from game_theory_experiments_v8_6_semantic_edits.fit_policy import load_semantic_cache
from game_theory_experiments_v8_6_test.build_test_embeddings import test_groups
from game_theory_experiments_v8_7_pairwise_game.models import PairwiseRanker
from game_theory_experiments_v8_8_constrained_game.fit_policy import (
    evaluate_policy, predictions_for_groups,
)

from . import SCHEMA_VERSION
from .config import (
    RESULT_DIR, SOURCE_EMBEDDINGS, SOURCE_POLICY, SOURCE_TEST,
    SOURCE_V86_SUMMARY,
)


TASK_KEYS = (
    "accuracy", "macro_f1", "evidence_precision", "evidence_recall",
    "evidence_f1", "fever_joint",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=str(SOURCE_POLICY))
    parser.add_argument("--test-rollouts", default=str(SOURCE_TEST))
    parser.add_argument("--embeddings", default=str(SOURCE_EMBEDDINGS))
    parser.add_argument("--result-dir", default=str(RESULT_DIR))
    return parser.parse_args()


def _delta(left, right):
    return {key: left[key] - right[key] for key in TASK_KEYS}


def main():
    args = parse_args()
    policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    if not policy.get("ready_for_test") or not policy.get("selection_enabled"):
        raise RuntimeError("V8.8 did not pass its frozen OOF/validation gate")
    game = test_groups(args.test_rollouts, 4)
    cache = load_semantic_cache(args.embeddings)
    value = ActionValueModel.from_dict(policy["value_model"])
    rankers = {
        action: PairwiseRanker.from_dict(model)
        for action, model in policy["rankers"].items()
    }
    predictions = predictions_for_groups(
        game, cache, value=value, rankers=rankers,
    )
    dynamic, traces = evaluate_policy(
        game, predictions,
        float(policy["add_threshold"]), float(policy["remove_threshold"]),
    )
    p_only = aggregate([
        proposer_result(cells["A-ACCEPT"]) for cells in game.values()
    ])
    excluded = set(policy.get("train_claim_keys", [])) | set(policy.get("valid_claim_keys", []))
    clean_game = {
        index: cells for index, cells in game.items()
        if cells["A-ACCEPT"]["claim_key"] not in excluded
    }
    clean_predictions = {index: predictions[index] for index in clean_game}
    clean_dynamic, clean_traces = evaluate_policy(
        clean_game, clean_predictions,
        float(policy["add_threshold"]), float(policy["remove_threshold"]),
    )
    clean_p = aggregate([
        proposer_result(cells["A-ACCEPT"]) for cells in clean_game.values()
    ])
    v86 = None
    if SOURCE_V86_SUMMARY.exists():
        v86 = json.loads(SOURCE_V86_SUMMARY.read_text(encoding="utf-8"))["full_test"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "policy_frozen_before_test": True,
        "oof_and_validation_gate_passed": True,
        "stagewise_diagnostic_because_test_was_previously_inspected": True,
        "gold_hidden_from_features_and_selection": True,
        "reused_p_reports_and_semantic_embeddings": True,
        "no_new_generation_or_embedding_calls": True,
        "full_test": dynamic,
        "full_same_p_only": p_only,
        "full_minus_p_only": _delta(dynamic, p_only),
        "full_v8_6_reference": v86,
        "full_minus_v8_6": _delta(dynamic, v86) if v86 else None,
        "clean_test_excluding_train_valid_overlap": clean_dynamic,
        "clean_same_p_only": clean_p,
        "clean_minus_p_only": _delta(clean_dynamic, clean_p),
        "overlap_claims_removed": len(game) - len(clean_game),
        "full_action_counts": dict(Counter(row["action"] for row in traces)),
        "clean_action_counts": dict(Counter(row["action"] for row in clean_traces)),
    }
    output = Path(args.result_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "v8_8_200_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    (output / "v8_8_200_traces.json").write_text(
        json.dumps(traces, indent=2), encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
