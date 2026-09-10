"""Evaluate the frozen FEVER policy on paper-test without refitting."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analyze import (
    deltas, deploy_from_predictions, evaluate, group_cells, oracle_rows,
    paired_bootstrap, policy_summary, predict_claim,
)
from .config import ARTIFACT_DIR, ROLLOUT_DIR
from .io_utils import load_jsonl, write_json
from .value_model import load_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", default=str(ROLLOUT_DIR / "test_game.jsonl"))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    args = parser.parse_args()
    artifact_dir = Path(args.artifact_dir)
    selection = __import__("json").loads(
        (artifact_dir / "selection_summary.json").read_text(encoding="utf-8")
    )
    if not selection["readiness"].get("frozen_test_allowed"):
        raise RuntimeError("validation readiness gate did not allow paper-test evaluation")
    packed, metadata = load_models(artifact_dir / "value_models.json")
    p_models = {name.split("::", 1)[1]: model for name, model in packed.items() if name.startswith("P::")}
    a_models = {name.split("::", 1)[1]: model for name, model in packed.items() if name.startswith("A::")}
    fixed_pair = tuple(metadata["fixed_pair"])
    grouped = group_cells(load_jsonl(args.test))
    predictions = {
        key: predict_claim(cells, p_models, a_models)
        for key, cells in grouped.items()
    }
    dynamic_rows = deploy_from_predictions(
        grouped, predictions, fixed_pair,
        float(metadata["p_margin"]), float(metadata["a_margin"]),
    )
    fixed_rows = [grouped[key][fixed_pair] for key in sorted(grouped)]
    summary = policy_summary(dynamic_rows, fixed_rows)
    oracle = evaluate(oracle_rows(grouped))
    result = {
        "schema_version": "fever-in-domain-test-1",
        "claims": len(grouped),
        "policy_refit_on_test": False,
        "fixed_pair": list(fixed_pair),
        "p_switch_margin": float(metadata["p_margin"]),
        "a_active_margin": float(metadata["a_margin"]),
        "test": summary,
        "oracle": oracle,
        "dynamic_minus_oracle": deltas(summary["dynamic"], oracle),
        "paired_bootstrap_dynamic_vs_fixed": paired_bootstrap(dynamic_rows, fixed_rows),
    }
    # Same-P shares each dynamically selected row's exact Proposer report.
    result["paired_bootstrap_dynamic_vs_same_p"] = _bootstrap_same_p(dynamic_rows)
    write_json(artifact_dir / "test_summary.json", result)
    print(f"Saved {artifact_dir / 'test_summary.json'}")


def _bootstrap_same_p(dynamic_rows):
    same_p_rows = []
    for row in dynamic_rows:
        clone = dict(row)
        clone["outcome"] = dict(row["outcome"])
        clone["outcome"]["final"] = dict(row["role_metrics"]["proposer"])
        same_p_rows.append(clone)
    return paired_bootstrap(dynamic_rows, same_p_rows)


if __name__ == "__main__":
    main()
