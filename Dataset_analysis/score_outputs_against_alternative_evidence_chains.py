"""Re-score every locally available paper output against repaired gold chains.

The script is deliberately offline: it does not call an LLM, alter a saved
prediction, or select a new policy.  It replaces only the evaluation target for
each claim and writes one audit JSON.  Distinct evidence chains remain distinct
alternatives; their sentence indices are never unioned.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from game_theory_experiments_v13_bonded_paj.data import (
    normalise_claim_text,
    offline_targets,
    prepare_clean_splits,
)
from game_theory_experiments_v5_full.metrics import macro_f1
from multiagent.common import evidence_prf_best_set, fever_style_correct


ROOT = Path(__file__).resolve().parent.parent
GENERATED = ROOT / "generated_outputs"
OUTPUT = ROOT / "results" / "recomputed_multi_chain_metrics.json"


PAPER_RECORDS = [
    *(GENERATED / "A_Series").glob("records_*_seed0.json"),
    *(GENERATED / "C_Series").glob("records_*_seed0.json"),
    GENERATED / "RQ1-E1" / "A3_200_item_records.json",
]

V5_VALIDATION_RECORDS = (
    GENERATED / "RQ2-E1" / "validation_selected_records.json"
)


def mean(values):
    values = [float(value) for value in values if not math.isnan(float(value))]
    return sum(values) / len(values) if values else float("nan")


def score_rows(path: Path, targets_by_statement: dict[str, dict]) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path}")
    scored = []
    for row in rows:
        key = normalise_claim_text(row["statement"])
        target = targets_by_statement.get(key)
        if target is None:
            raise ValueError(f"No repaired test target for {row['statement']!r}")
        gold_sets = [set(chain) for chain in target["gold_evidence_sets"]]
        evidence = row.get("pred_evidence", row.get("predicted_evidence", []))
        label = int(row.get("pred_label", row.get("predicted_label", -1)))
        precision, recall, f1 = evidence_prf_best_set(evidence, gold_sets)
        fever = fever_style_correct(
            label, int(target["true_label"]), evidence, gold_sets
        )
        scored.append(
            {
                "true_label": int(target["true_label"]),
                "pred_label": label,
                "evidence_precision": precision,
                "evidence_recall": recall,
                "evidence_f1": f1,
                "fever_joint": bool(fever),
                "old_evidence_f1": float(row.get("ev_f1", f1)),
                "old_fever_joint": bool(row.get("fever_ok", fever)),
                "gold_evidence_set_count": len(gold_sets),
            }
        )
    gold = [row["true_label"] for row in scored]
    predicted = [row["pred_label"] for row in scored]
    return {
        "source": str(path.relative_to(ROOT)),
        "n": len(scored),
        "metrics": {
            "accuracy": mean(g == p for g, p in zip(gold, predicted)),
            "macro_f1": macro_f1(gold, predicted),
            "evidence_precision": mean(row["evidence_precision"] for row in scored),
            "evidence_recall": mean(row["evidence_recall"] for row in scored),
            "evidence_f1": mean(row["evidence_f1"] for row in scored),
            "fever_joint": mean(row["fever_joint"] for row in scored),
        },
        "target_audit": {
            "retained_gold_evidence_sets": sum(
                row["gold_evidence_set_count"] for row in scored
            ),
            "claims_with_changed_evidence_f1": sum(
                abs(row["evidence_f1"] - row["old_evidence_f1"]) > 1e-12
                for row in scored
            ),
            "claims_with_changed_fever_joint": sum(
                row["fever_joint"] != row["old_fever_joint"] for row in scored
            ),
        },
    }


def score_v5_clean_validation(path: Path, clean_valid: list[dict]) -> dict:
    """Re-score the locally retained V5 output on the canonical clean 58 claims."""

    raw_rows = json.loads(path.read_text(encoding="utf-8"))
    first_output_by_claim = {}
    for row in raw_rows:
        first_output_by_claim.setdefault(normalise_claim_text(row["statement"]), row)

    scored = []
    for clean_row in clean_valid:
        key = normalise_claim_text(clean_row["statement"])
        row = first_output_by_claim.get(key)
        if row is None:
            raise ValueError(f"No V5 output for clean validation claim {key!r}")
        target = offline_targets(clean_row)
        gold_sets = [set(chain) for chain in target["gold_evidence_sets"]]
        final = row["outcome"]["final"]
        evidence = final.get("evidence", [])
        label = int(final.get("label", -1))
        precision, recall, f1 = evidence_prf_best_set(evidence, gold_sets)
        fever = fever_style_correct(
            label, int(target["true_label"]), evidence, gold_sets
        )
        scored.append(
            {
                "true_label": int(target["true_label"]),
                "pred_label": label,
                "evidence_precision": precision,
                "evidence_recall": recall,
                "evidence_f1": f1,
                "fever_joint": bool(fever),
                "old_evidence_f1": float(final.get("evidence_f1", f1)),
                "old_fever_joint": bool(row["outcome"].get("fever_ok", fever)),
                "gold_evidence_set_count": len(gold_sets),
            }
        )

    gold = [row["true_label"] for row in scored]
    predicted = [row["pred_label"] for row in scored]
    old_metrics = {
        "evidence_precision": mean(
            first_output_by_claim[normalise_claim_text(row["statement"])]["outcome"]["final"]["evidence_precision"]
            for row in clean_valid
        ),
        "evidence_recall": mean(
            first_output_by_claim[normalise_claim_text(row["statement"])]["outcome"]["final"]["evidence_recall"]
            for row in clean_valid
        ),
        "evidence_f1": mean(row["old_evidence_f1"] for row in scored),
        "fever_joint": mean(row["old_fever_joint"] for row in scored),
    }
    new_metrics = {
        "accuracy": mean(g == p for g, p in zip(gold, predicted)),
        "macro_f1": macro_f1(gold, predicted),
        "evidence_precision": mean(row["evidence_precision"] for row in scored),
        "evidence_recall": mean(row["evidence_recall"] for row in scored),
        "evidence_f1": mean(row["evidence_f1"] for row in scored),
        "fever_joint": mean(row["fever_joint"] for row in scored),
    }
    return {
        "source": str(path.relative_to(ROOT)),
        "scope": "canonical clean validation claims; one frozen output per claim",
        "n": len(scored),
        "archived_first_chain_metrics_on_same_58": old_metrics,
        "repaired_multi_chain_metrics": new_metrics,
        "delta_repaired_minus_archived": {
            key: new_metrics[key] - old_metrics[key]
            for key in old_metrics
        },
        "target_audit": {
            "retained_gold_evidence_sets": sum(
                row["gold_evidence_set_count"] for row in scored
            ),
            "claims_with_changed_evidence_f1": sum(
                abs(row["evidence_f1"] - row["old_evidence_f1"]) > 1e-12
                for row in scored
            ),
            "claims_with_changed_fever_joint": sum(
                row["fever_joint"] != row["old_fever_joint"] for row in scored
            ),
        },
    }


def main() -> None:
    clean, split_audit = prepare_clean_splits()
    targets = {
        normalise_claim_text(row["statement"]): offline_targets(row)
        for row in clean["test"]
    }
    sources = []
    seen = set()
    for path in PAPER_RECORDS:
        path = Path(path)
        if not path.exists() or path.resolve() in seen:
            continue
        seen.add(path.resolve())
        sources.append(score_rows(path, targets))
    chapter45_sources = []
    if V5_VALIDATION_RECORDS.exists():
        chapter45_sources.append(
            score_v5_clean_validation(V5_VALIDATION_RECORDS, clean["valid"])
        )
    report = {
        "schema_version": "multi-chain-offline-rescore-1",
        "policy_or_generation_changed": False,
        "gold_chain_rule": "score against the best distinct reference chain; never union chains",
        "clean_split_sizes": {name: len(rows) for name, rows in clean.items()},
        "retained_gold_evidence_sets": {
            name: split_audit["splits"][name]["retained_gold_evidence_sets"]
            for name in ("train", "valid", "test")
        },
        "rescored_local_sources": sources,
        "rescored_chapter45_available_sources": chapter45_sources,
        "not_rescored_without_claim_level_cache": [
            "RQ1-E2/RQ1-E3 historical V8.3/V8.5 validation aggregates",
            "RQ3-E1 V8.8 validation and 200-test outputs",
            "RQ3-E2 V15 train/validation game matrices",
        ],
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT}")
    print(f"Rescored {len(sources)} local record files")


if __name__ == "__main__":
    main()
