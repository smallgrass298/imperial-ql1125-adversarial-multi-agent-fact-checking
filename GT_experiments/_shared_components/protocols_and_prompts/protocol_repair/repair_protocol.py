"""Classify V11.6 failures and conservatively repair format-only errors."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from multiagent import common
from game_theory_experiments_v2.run_experiment import extract_field
from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v11_6_conditional_adversary.payoffs import materialise_v116

from . import SCHEMA_VERSION
from .config import (
    ARTIFACT_DIR,
    PROTOCOL_INVALID_PENALTY,
    ROLLOUT_DIR,
    SOURCE_ROLLOUT_DIR,
)


RESPONSE_ALIASES = {
    "CONFIRM_P": "CONFIRM_P", "CONFIRM": "CONFIRM_P", "AGREE": "CONFIRM_P",
    "AGREE_WITH_P": "CONFIRM_P", "KEEP_P": "CONFIRM_P",
    "CORRECT_P": "CORRECT_P", "CORRECT": "CORRECT_P", "CHALLENGE": "CORRECT_P",
    "REVISE_P": "CORRECT_P", "OVERTURN_P": "CORRECT_P",
}
ERROR_ALIASES = {
    "NONE": "NONE", "NO_ERROR": "NONE", "N/A": "NONE", "NA": "NONE",
    "CONTRADICTION": "CONTRADICTION", "FALSE_CLAIM": "CONTRADICTION",
    "BOUNDARY": "BOUNDARY", "SCOPE": "BOUNDARY", "PARTIAL_TRUTH": "BOUNDARY",
    "ATTRIBUTION": "ATTRIBUTION", "ENTITY": "ATTRIBUTION",
    "DATE_QUANTITY": "DATE_QUANTITY", "DATE": "DATE_QUANTITY",
    "QUANTITY": "DATE_QUANTITY", "TEMPORAL": "DATE_QUANTITY",
    "MISSING_COMPONENT": "MISSING_COMPONENT", "OMISSION": "MISSING_COMPONENT",
}
JUSTIFIED_ALIASES = {
    "YES": "YES", "Y": "YES", "TRUE": "YES", "REQUIRED": "YES",
    "NO": "NO", "N": "NO", "FALSE": "NO", "NOT_REQUIRED": "NO",
}


def _normalise(raw, aliases):
    value = re.sub(r"[\s-]+", "_", str(raw).upper().strip())
    return aliases.get(value, value)


def _label(raw):
    value = extract_field(raw, "VERDICT")
    return common.parse_label(f"VERDICT: {value}", scan_from_end=False)


def _evidence(raw):
    return sorted({
        int(value) for value in re.findall(
            r"\d+", extract_field(raw, "EVIDENCE_SENTENCES"),
        )
    })


def diagnose_and_repair(row):
    original = row["adversary"]
    raw = str(original.get("raw_output", ""))
    p_label = row["proposer"].get("label")
    visible = set(int(value) for value in row["visible_evidence_indices"])
    raw_response = extract_field(raw, "RESPONSE").upper().strip()
    raw_error = extract_field(raw, "ERROR_TYPE").upper().strip()
    raw_justified = extract_field(raw, "CHANGE_JUSTIFIED").upper().strip()
    response = _normalise(raw_response, RESPONSE_ALIASES)
    error = _normalise(raw_error, ERROR_ALIASES)
    justified = _normalise(raw_justified, JUSTIFIED_ALIASES)
    label = _label(raw)
    evidence = _evidence(raw)
    inferred_response = False
    if response not in {"CONFIRM_P", "CORRECT_P"}:
        if label == p_label and justified == "NO" and error == "NONE":
            response = "CONFIRM_P"
            inferred_response = True
        elif (
            label in {0, 1, 2} and label != p_label
            and justified == "YES" and error in {
                "CONTRADICTION", "BOUNDARY", "ATTRIBUTION",
                "DATE_QUANTITY", "MISSING_COMPONENT",
            }
        ):
            response = "CORRECT_P"
            inferred_response = True

    reasons = []
    if label not in {0, 1, 2}:
        reasons.append("invalid_label")
    if not evidence:
        reasons.append("empty_evidence")
    if set(evidence) - visible:
        reasons.append("citation_outside_pool")
    if response not in {"CONFIRM_P", "CORRECT_P"}:
        reasons.append("invalid_response")
    if error not in {
        "NONE", "CONTRADICTION", "BOUNDARY", "ATTRIBUTION",
        "DATE_QUANTITY", "MISSING_COMPONENT",
    }:
        reasons.append("invalid_error_type")
    if justified not in {"YES", "NO"}:
        reasons.append("invalid_change_justified")
    if response == "CONFIRM_P":
        if label != p_label:
            reasons.append("confirm_label_mismatch")
        if justified != "NO":
            reasons.append("confirm_requires_no")
        if error != "NONE":
            reasons.append("confirm_requires_none")
    if response == "CORRECT_P":
        if label == p_label:
            reasons.append("correct_same_label")
        if justified != "YES":
            reasons.append("correct_requires_yes")
        if error == "NONE":
            reasons.append("correct_requires_specific_error")

    if reasons:
        fallback = dict(original)
        fallback.update({
            "role": "ProtocolFailureSafeFallback",
            "response": "PROTOCOL_FALLBACK",
            "label": p_label,
            "evidence": sorted(set(row["proposer"].get("evidence", []))),
            "target_component": "",
            "error_type": "NONE",
            "change_justified": "NO",
            "challenge_status": "NO_VALID_CHALLENGE",
            "attack_type": "NONE",
            "parsed_ok": False,
            "citations_valid": True,
            "protocol_semantics_ok": False,
            "protocol_fallback": True,
            "protocol_failure_reasons": reasons,
        })
        return fallback, {
            "status": "safe_fallback", "reasons": reasons,
            "raw_response": raw_response, "raw_error": raw_error,
            "raw_justified": raw_justified,
        }

    repaired = dict(original)
    repaired.update({
        "response": response,
        "label": label,
        "evidence": evidence,
        "error_type": error,
        "change_justified": justified,
        "challenge_status": (
            "POTENTIAL_CHALLENGE" if response == "CORRECT_P"
            else "NO_VALID_CHALLENGE"
        ),
        "attack_type": error,
        "parsed_ok": True,
        "citations_valid": True,
        "protocol_semantics_ok": True,
        "protocol_fallback": False,
        "protocol_repaired": not bool(original.get("parsed_ok")),
        "protocol_repair_kind": (
            "inferred_response" if inferred_response else
            "normalised_fields" if not bool(original.get("parsed_ok")) else
            "already_valid"
        ),
        "protocol_failure_reasons": [],
    })
    return repaired, {
        "status": repaired["protocol_repair_kind"], "reasons": [],
        "raw_response": raw_response, "raw_error": raw_error,
        "raw_justified": raw_justified,
    }


def rematerialise(row, adversary):
    output = materialise_v116(
        row,
        adversary,
        defense=row.get("defense_packet"),
        passes=row.get("arbitration_passes", []),
    )
    output["schema_version"] = SCHEMA_VERSION
    if adversary.get("protocol_fallback"):
        output["payoffs"]["features"]["protocol_invalid_penalty"] = PROTOCOL_INVALID_PENALTY
        output["payoffs"]["a_local"] -= PROTOCOL_INVALID_PENALTY
        output["payoffs"]["adversary_utility"] -= PROTOCOL_INVALID_PENALTY
        output["payoffs"]["joint_utility"] -= PROTOCOL_INVALID_PENALTY / 2.0
        output["outcome"]["events"]["a_protocol_safe_fallback"] = True
    else:
        output["payoffs"]["features"]["protocol_invalid_penalty"] = 0.0
        output["outcome"]["events"]["a_protocol_safe_fallback"] = False
    return output


def process_split(source, output):
    rows = load_jsonl(source)
    if not rows:
        raise RuntimeError(f"No V11.6 rows in {source}")
    output = Path(output)
    if output.exists():
        output.unlink()
    status = Counter()
    reasons = Counter()
    raw_responses = Counter()
    raw_errors = Counter()
    raw_justified = Counter()
    by_action = Counter()
    for row in rows:
        repaired, audit = diagnose_and_repair(row)
        status[audit["status"]] += 1
        reasons.update(audit["reasons"])
        raw_responses[audit["raw_response"] or "<MISSING>"] += 1
        raw_errors[audit["raw_error"] or "<MISSING>"] += 1
        raw_justified[audit["raw_justified"] or "<MISSING>"] += 1
        by_action[(row["a_action"], audit["status"])] += 1
        append_jsonl(output, rematerialise(row, repaired))
    return {
        "rows": len(rows),
        "status_counts": dict(status),
        "failure_reason_counts": dict(reasons),
        "raw_response_counts": dict(raw_responses),
        "raw_error_counts": dict(raw_errors),
        "raw_change_justified_counts": dict(raw_justified),
        "by_action_status": {
            f"{action}|{value}": count
            for (action, value), count in sorted(by_action.items())
        },
        "semantic_contradictions_never_force_repaired": True,
        "unrepaired_cells_use_p_safe_fallback": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=str(SOURCE_ROLLOUT_DIR))
    parser.add_argument("--output-dir", default=str(ROLLOUT_DIR))
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    args = parser.parse_args()
    source = Path(args.source_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "gold_used_for_protocol_repair": False,
        "train": process_split(
            source / "train_game.jsonl", output / "train_repaired_game.jsonl",
        ),
        "validation": process_split(
            source / "valid_game.jsonl", output / "valid_repaired_game.jsonl",
        ),
    }
    write_json(Path(args.artifact_dir) / "protocol_repair_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

