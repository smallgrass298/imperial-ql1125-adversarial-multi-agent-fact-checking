"""Compute V8 fixed controls and a clearly labelled non-deployable oracle bound."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import A_ACTIONS, ARTIFACT_DIR, ROLLOUT_DIR
from .fit_policy import _clean_split, _groups
from .metrics import evaluate
from .runtime import load_jsonl, write_json


def _action_diagnostics(rows):
    audits = [row for row in rows if row["a_action"] != "A-ACCEPT"]
    events = [row["outcome"]["events"] for row in audits]
    def mean(values):
        values = [float(value) for value in values]
        return sum(values) / len(values) if values else 0.0
    return {
        "n": len(rows),
        "audit_n": len(audits),
        "proposal_rate": mean(event["proposed"] for event in events),
        "accepted_rate": mean(event["accepted"] for event in events),
        "protocol_invalid_rate": mean(event["protocol_invalid"] for event in events),
        "beneficial_rate": mean(event["beneficial"] for event in events),
        "harmful_rate": mean(event["harmful"] for event in events),
        "mean_a_local": mean(row["payoffs"]["a_local"] for row in rows),
        "mean_label_delta": mean(row["outcome"]["events"]["label_delta"] for row in rows),
        "mean_evidence_precision_delta": mean(row["outcome"]["events"]["evidence_precision_delta"] for row in rows),
        "mean_evidence_recall_delta": mean(row["outcome"]["events"]["evidence_recall_delta"] for row in rows),
        "mean_evidence_f1_delta": mean(row["outcome"]["events"]["evidence_f1_delta"] for row in rows),
        "mean_fever_delta": mean(row["outcome"]["events"]["fever_delta"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROLLOUT_DIR / "train_game.jsonl"))
    parser.add_argument("--valid", default=str(ROLLOUT_DIR / "valid_game.jsonl"))
    parser.add_argument("--output", default=str(ARTIFACT_DIR / "offline_controls_summary.json"))
    args = parser.parse_args()
    raw_train, raw_valid = load_jsonl(args.train), load_jsonl(args.valid)
    valid = _clean_split(raw_valid)
    valid_keys = {row["claim_key"] for row in valid}
    train = _clean_split(raw_train, valid_keys)
    train_groups, valid_groups = _groups(train), _groups(valid)
    fixed = {}
    diagnostics = {"train": {}, "valid": {}}
    for action in A_ACTIONS:
        train_rows = [cells[action] for cells in train_groups.values()]
        valid_rows = [cells[action] for cells in valid_groups.values()]
        fixed[action] = {"train": evaluate(train_rows), "validation": evaluate(valid_rows)}
        diagnostics["train"][action] = _action_diagnostics(train_rows)
        diagnostics["valid"][action] = _action_diagnostics(valid_rows)
    best_fixed = max(
        sorted(A_ACTIONS),
        key=lambda action: fixed[action]["train"]["mean_joint_utility"],
    )
    # The oracle uses realised utility to measure the available upper bound.
    oracle_valid = [
        max(cells.values(), key=lambda row: row["payoffs"]["a_local"])
        for cells in valid_groups.values()
    ]
    summary = {
        "fixed_controls": fixed,
        "train_selected_best_fixed_action": best_fixed,
        "train_selected_best_fixed_validation": fixed[best_fixed]["validation"],
        "action_quality_diagnostics": diagnostics,
        "oracle_validation_upper_bound": evaluate(oracle_valid),
        "oracle_warning": "Gold-dependent post-hoc upper bound only; not a deployable policy and not a test result.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, summary)
    print(f"Best fixed action selected on clean train: {best_fixed}")
    print(f"Best fixed validation: {fixed[best_fixed]['validation']}")
    print(f"Oracle validation upper bound: {summary['oracle_validation_upper_bound']}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
