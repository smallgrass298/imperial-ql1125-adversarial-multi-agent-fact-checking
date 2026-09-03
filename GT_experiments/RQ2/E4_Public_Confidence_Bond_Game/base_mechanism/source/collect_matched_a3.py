"""Collect the original strong A3 branch from an exactly shared P report.

This collector is deliberately a *matched* control.  It never calls the
Proposer: every A3 rollout starts from the byte-identical ``raw_output`` saved
by ``collect_shared_p``.  Generation sees only public claim/evidence fields;
gold labels and gold evidence are attached later by :func:`materialise_offline`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from game_theory_experiments_v4.runtime import append_jsonl, load_jsonl, write_json
from game_theory_experiments_v5_full.metrics import macro_f1
from multiagent import agents, common

from . import SCHEMA_VERSION
from .config import BUDGETS, MATCHED_A3_DIR, SHARED_P_DIR
from .payoffs import role_metrics


MATCHED_SCHEMA_VERSION = f"{SCHEMA_VERSION}-matched-a3"
PUBLIC_FIELDS = (
    "split",
    "index",
    "article_id",
    "claim_key",
    "exact_claim_key",
    "statement",
    "numbered_ruling",
    "visible_evidence_indices",
    "filtered_verdict_sentence_indices",
    "evidence_filter_version",
    "proposer",
    "p_report_hash",
)
FORBIDDEN_GENERATION_FIELDS = frozenset(
    {"true_label", "gold_label", "gold_evidence_sets", "gold", "offline_gold"}
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), required=True)
    parser.add_argument("--input", default=None, help="Merged shared-P JSONL")
    parser.add_argument("--output", default=None, help="Matched-A3 shard JSONL")
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--max-tok-adversary", type=int, default=BUDGETS.matched_a3_adversary
    )
    parser.add_argument("--max-tok-judge", type=int, default=BUDGETS.matched_a3_judge)
    return parser.parse_args(argv)


def report_hash(proposer: Mapping[str, Any]) -> str:
    """SHA-256 of the exact generated P text (the cross-branch identity key)."""

    if "raw_output" not in proposer:
        raise KeyError("shared proposer requires raw_output")
    return hashlib.sha256(str(proposer["raw_output"]).encode("utf-8")).hexdigest()


def normalise_shared_row(row: Mapping[str, Any]) -> dict:
    """Normalise the declared shared-P schema and its nested provenance form.

    Early V13 shared-P shards stored targets under ``offline_targets`` and
    hashes under ``hashes``.  Normalising at the input boundary keeps those
    auditable shards usable while every matched-A3 output follows one explicit
    top-level contract.
    """

    output = copy.deepcopy(dict(row))
    if "index" not in output and "clean_index" in output:
        output["index"] = int(output["clean_index"])
    hashes = output.get("hashes") if isinstance(output.get("hashes"), Mapping) else {}
    if "p_report_hash" not in output and hashes.get("p_report_sha256"):
        output["p_report_hash"] = str(hashes["p_report_sha256"])
    if "p_prompt_hash" not in output and hashes.get("proposer_prompt_sha256"):
        output["p_prompt_hash"] = str(hashes["proposer_prompt_sha256"])
    targets = (
        output.get("offline_targets")
        if isinstance(output.get("offline_targets"), Mapping)
        else {}
    )
    if "true_label" not in output and targets.get("true_label") is not None:
        output["true_label"] = int(targets["true_label"])
    if "gold_evidence_sets" not in output and targets.get("gold_evidence_sets") is not None:
        output["gold_evidence_sets"] = copy.deepcopy(targets["gold_evidence_sets"])
    return output


def _require_shared_row(row: Mapping[str, Any], split: str | None = None) -> None:
    missing = [
        field for field in (*PUBLIC_FIELDS, "true_label", "gold_evidence_sets")
        if field not in row
    ]
    if missing:
        raise KeyError(f"shared-P row missing fields: {', '.join(missing)}")
    if split is not None and str(row.get("split")) != str(split):
        raise ValueError(
            f"shared-P split mismatch: expected {split!r}, got {row.get('split')!r}"
        )
    observed = report_hash(row["proposer"])
    if observed != str(row["p_report_hash"]):
        raise ValueError("shared-P p_report_hash does not match proposer.raw_output")


def public_projection(row: Mapping[str, Any], split: str | None = None) -> dict:
    """Copy only fields an online A3 rollout is allowed to observe."""

    row = normalise_shared_row(row)
    _require_shared_row(row, split)
    public = {field: copy.deepcopy(row[field]) for field in PUBLIC_FIELDS}
    # Prompt provenance is safe to retain, but never copy arbitrary fields from
    # a gold-bearing shared record into the generation object.
    public["shared_p_prompt_hashes"] = {
        key: copy.deepcopy(row[key])
        for key in ("p_prompt_hash", "proposer_prompt_hash", "prompt_hash")
        if key in row
    }
    if FORBIDDEN_GENERATION_FIELDS & set(public):  # defensive invariant
        raise AssertionError("gold leaked into the public generation projection")
    return public


def offline_gold(row: Mapping[str, Any]) -> dict:
    """Extract answer-key fields before the public projection is generated."""

    row = normalise_shared_row(row)
    _require_shared_row(row)
    return {
        "true_label": int(row["true_label"]),
        "gold_evidence_sets": [
            sorted({int(value) for value in values})
            for values in row["gold_evidence_sets"]
        ],
    }


def _extract_reason(text: str) -> str:
    # Byte-for-byte equivalent policy to multiagent.run_multiagent._extract_reason.
    for line in str(text).split("\n"):
        stripped = line.strip()
        if stripped.lower().startswith("reason"):
            return stripped.split(":", 1)[-1].strip()[:300]
    return str(text).strip()[:300]


def _role_from_raw(raw: str, prompt: str, prompt_tokens: int, generated_tokens: int,
                   latency_s: float, role: str) -> dict:
    label = common.parse_label(raw, scan_from_end=False)
    return {
        "role": role,
        "raw_output": raw,
        "label": label,
        "evidence": sorted(common.parse_evidence_indices(raw)),
        "reason": _extract_reason(raw),
        "parsed_ok": label in {0, 1, 2},
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_tokens": int(prompt_tokens),
        "generated_tokens": int(generated_tokens),
        "latency_s": float(latency_s),
    }


def _generate_turn(model, tokenizer, prompt: str, max_tokens: int, role: str) -> dict:
    """One original-A3 greedy turn.  This API accepts no answer-key input."""

    started = time.time()
    raw, prompt_tokens, generated_tokens = common.generate(
        model,
        tokenizer,
        agents.SYSTEM_MSG,
        [{"role": "user", "content": prompt}],
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
    )
    return _role_from_raw(
        raw,
        prompt,
        prompt_tokens,
        generated_tokens,
        time.time() - started,
        role,
    )


def _proposer_block(proposer: Mapping[str, Any]) -> str:
    return agents.format_block(
        "Proposer",
        int(proposer.get("label", -1)),
        proposer.get("evidence", []),
        str(proposer.get("reason", "")),
        common.TARGET_NAMES,
    )


def collect_gold_free(
    model,
    tokenizer,
    public: Mapping[str, Any],
    *,
    max_tok_adversary: int = BUDGETS.matched_a3_adversary,
    max_tok_judge: int = BUDGETS.matched_a3_judge,
) -> dict:
    """Run only original A3's A and J from one already-generated public P."""

    leaked = FORBIDDEN_GENERATION_FIELDS & set(public)
    if leaked:
        raise ValueError(f"gold-bearing keys passed to generation: {sorted(leaked)}")
    proposer = copy.deepcopy(public["proposer"])
    expected_hash = str(public["p_report_hash"])
    if report_hash(proposer) != expected_hash:
        raise ValueError("public proposer no longer matches p_report_hash")

    p_block = _proposer_block(proposer)
    a_prompt = agents.adversary_prompt(
        str(public["statement"]), str(public["numbered_ruling"]), p_block
    )
    adversary = _generate_turn(
        model, tokenizer, a_prompt, int(max_tok_adversary), "Adversary"
    )
    a_block = agents.format_block(
        "Adversary",
        adversary["label"],
        adversary["evidence"],
        adversary["reason"],
        common.TARGET_NAMES,
    )
    j_prompt = agents.judge_prompt(
        str(public["statement"]),
        str(public["numbered_ruling"]),
        p_block + "\n\n" + a_block,
    )
    judge = _generate_turn(model, tokenizer, j_prompt, int(max_tok_judge), "Judge")

    # Original A3 fallback: an unparseable Judge returns exactly P's label and
    # evidence.  The later majority-class default is retained only for the rare
    # case in which both the shared P and J are unparseable.
    judge_fallback_to_p = not judge["parsed_ok"]
    chosen = proposer if judge_fallback_to_p else judge
    raw_label = int(chosen.get("label", -1))
    final_label = raw_label if raw_label in {0, 1, 2} else 2
    final = {
        "label": final_label,
        "raw_decision_label": raw_label,
        "evidence": sorted({int(value) for value in chosen.get("evidence", [])}),
        "reason": str(chosen.get("reason", "")),
        "parsed_ok": raw_label in {0, 1, 2},
        "label_source": "P" if judge_fallback_to_p else "J",
        "evidence_source": "P" if judge_fallback_to_p else "J",
        "judge_fallback_to_p": judge_fallback_to_p,
        "double_parse_failure_defaulted_to_false": raw_label not in {0, 1, 2},
    }
    output = {key: copy.deepcopy(value) for key, value in public.items()}
    output.update({
        "schema_version": MATCHED_SCHEMA_VERSION,
        "phase": "gold_free_generation",
        "rollout_id": (
            f"v13-matched-a3:{public['split']}:{int(public['index'])}:"
            f"{expected_hash[:16]}"
        ),
        "proposer": proposer,
        "adversary": adversary,
        "judge": judge,
        "outcome": {
            "final": final,
            "llm_calls_after_shared_p": 2,
            "total_prompt_tokens_after_shared_p": (
                adversary["prompt_tokens"] + judge["prompt_tokens"]
            ),
            "total_generated_tokens_after_shared_p": (
                adversary["generated_tokens"] + judge["generated_tokens"]
            ),
            "latency_s_after_shared_p": adversary["latency_s"] + judge["latency_s"],
        },
        "matched_p_report_hash": report_hash(proposer),
        "information_policy": {
            "proposer_regenerated": False,
            "shared_p_byte_identical": True,
            "generation_sees_gold": False,
            "gold_attached_only_offline": True,
            "adversary_prompt": "multiagent.agents.adversary_prompt",
            "judge_prompt": "multiagent.agents.judge_prompt",
            "judge_failure_policy": "fallback_to_shared_P",
        },
    })
    if output["matched_p_report_hash"] != output["p_report_hash"]:
        raise AssertionError("matched A3 changed the shared P report")
    return output


def materialise_offline(generated: Mapping[str, Any], gold: Mapping[str, Any]) -> dict:
    """Attach gold and P/A/J/final metrics after the A3 decision is frozen."""

    if FORBIDDEN_GENERATION_FIELDS & set(generated):
        raise ValueError("generated record unexpectedly contains answer-key fields")
    true_label = int(gold["true_label"])
    gold_sets = [set(int(value) for value in values) for values in gold["gold_evidence_sets"]]
    output = copy.deepcopy(dict(generated))
    final = output["outcome"]["final"]
    scored_final = role_metrics(final, true_label, gold_sets)
    scored_final.update({
        "reason": final.get("reason", ""),
        "parsed_ok": bool(final.get("parsed_ok")),
        "label_source": final["label_source"],
        "evidence_source": final["evidence_source"],
        "judge_fallback_to_p": final["judge_fallback_to_p"],
        "raw_decision_label": final["raw_decision_label"],
        "double_parse_failure_defaulted_to_false": final[
            "double_parse_failure_defaulted_to_false"
        ],
    })
    role_scores = {
        "proposer": role_metrics(output["proposer"], true_label, gold_sets),
        "adversary": role_metrics(output["adversary"], true_label, gold_sets),
        "judge": role_metrics(output["judge"], true_label, gold_sets),
        "final": scored_final,
    }
    output.update({
        "phase": "offline_materialised",
        "true_label": true_label,
        "gold_evidence_sets": [sorted(values) for values in gold_sets],
        "offline_gold": {
            "true_label": true_label,
            "gold_evidence_sets": [sorted(values) for values in gold_sets],
        },
        "role_metrics": role_scores,
    })
    output["outcome"]["final"] = scored_final
    output["outcome"]["fever_ok"] = scored_final["fever_ok"]
    return output


def aggregate_offline(records) -> dict:
    records = list(records)
    if not records:
        return {"n": 0}
    if any(row.get("phase") != "offline_materialised" for row in records):
        raise ValueError("aggregate_offline requires materialised rows")
    gold = [int(row["true_label"]) for row in records]
    finals = [row["outcome"]["final"] for row in records]
    pred = [int(row["label"]) for row in finals]
    mean = lambda values: sum(float(value) for value in values) / len(records)
    return {
        "n": len(records),
        "accuracy": mean(left == right for left, right in zip(gold, pred)),
        "macro_f1": macro_f1(gold, pred),
        "evidence_precision": mean(row["evidence_precision"] for row in finals),
        "evidence_recall": mean(row["evidence_recall"] for row in finals),
        "evidence_f1": mean(row["evidence_f1"] for row in finals),
        "fever_joint": mean(row["fever_ok"] for row in finals),
        "source_counts": dict(Counter(row["label_source"] for row in finals)),
        "judge_parse_failure_rate": mean(
            not row["judge"]["parsed_ok"] for row in records
        ),
        "all_shared_p_hashes_match": all(
            row["p_report_hash"] == row["matched_p_report_hash"] for row in records
        ),
    }


def select_shard(rows, num_shards: int, shard_index: int, max_samples=None):
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    rows = list(rows)
    if max_samples is not None:
        rows = rows[: int(max_samples)]
    return [
        row for position, row in enumerate(rows)
        if position % num_shards == shard_index
    ]


def _validate_existing(existing, source_by_id):
    completed = set()
    for row in existing:
        rollout_id = row["rollout_id"]
        if rollout_id in completed:
            raise ValueError(f"duplicate existing rollout_id: {rollout_id}")
        completed.add(rollout_id)
        index = int(row["index"])
        if index not in source_by_id:
            raise ValueError(f"existing output index {index} is absent from current input shard")
        source = source_by_id[index]
        expected_id = (
            f"v13-matched-a3:{source['split']}:{index}:"
            f"{source['p_report_hash'][:16]}"
        )
        if rollout_id != expected_id:
            raise ValueError(f"unexpected existing rollout_id at index {index}")
        if row.get("p_report_hash") != source.get("p_report_hash"):
            raise ValueError(f"existing output P hash differs at index {index}")
        if row.get("matched_p_report_hash") != source.get("p_report_hash"):
            raise ValueError(f"existing matched P hash differs at index {index}")
        if row.get("evidence_filter_version") != source.get("evidence_filter_version"):
            raise ValueError(f"existing evidence filter differs at index {index}")
    return completed


def main(argv=None):
    args = parse_args(argv)
    input_path = Path(args.input or SHARED_P_DIR / f"{args.split}_shared_p.jsonl")
    output_path = Path(
        args.output
        or MATCHED_A3_DIR
        / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl"
    )
    source_rows = [normalise_shared_row(row) for row in load_jsonl(input_path)]
    for row in source_rows:
        _require_shared_row(row, args.split)
    selected = select_shard(
        source_rows, args.num_shards, args.shard_index, args.max_samples
    )
    indices = [int(row["index"]) for row in selected]
    if len(indices) != len(set(indices)):
        raise ValueError("shared-P input has duplicate indices in this shard")
    source_by_id = {int(row["index"]): row for row in selected}
    existing = load_jsonl(output_path)
    completed = _validate_existing(existing, source_by_id)
    pending = []
    for row in selected:
        expected = (
            f"v13-matched-a3:{args.split}:{int(row['index'])}:"
            f"{row['p_report_hash'][:16]}"
        )
        if expected not in completed:
            pending.append(row)
    print(
        f"V13 matched A3 split={args.split} shard={args.shard_index}/{args.num_shards} "
        f"claims={len(selected)} completed={len(existing)} pending={len(pending)}",
        flush=True,
    )
    model = tokenizer = None
    if pending:
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    for position, row in enumerate(pending, 1):
        public = public_projection(row, args.split)
        generated = collect_gold_free(
            model,
            tokenizer,
            public,
            max_tok_adversary=args.max_tok_adversary,
            max_tok_judge=args.max_tok_judge,
        )
        materialised = materialise_offline(generated, offline_gold(row))
        append_jsonl(output_path, materialised)
        existing.append(materialised)
        completed.add(materialised["rollout_id"])
        print(
            f"claim {position}/{len(pending)} index={row['index']} "
            f"elapsed={(time.time() - started) / 3600:.2f}h",
            flush=True,
        )
    expected_ids = {
        f"v13-matched-a3:{args.split}:{int(row['index'])}:{row['p_report_hash'][:16]}"
        for row in selected
    }
    observed = [row for row in existing if row["rollout_id"] in expected_ids]
    if {row["rollout_id"] for row in observed} != expected_ids:
        raise RuntimeError("matched A3 shard is incomplete")
    write_json(output_path.with_suffix(".summary.json"), aggregate_offline(observed))
    write_json(output_path.with_suffix(".manifest.json"), {
        "schema_version": MATCHED_SCHEMA_VERSION,
        "split": args.split,
        "source": str(input_path),
        "output": str(output_path),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "claims": len(selected),
        "observed_rollouts": len(observed),
        "new_rollouts": len(pending),
        "proposer_calls": 0,
        "adversary_calls": len(pending),
        "judge_calls": len(pending),
        "all_shared_p_hashes_match": all(
            row["p_report_hash"] == row["matched_p_report_hash"] for row in observed
        ),
        "generation_sees_gold": False,
        "model": args.model,
        "budgets": {
            "adversary": args.max_tok_adversary,
            "judge": args.max_tok_judge,
        },
    })
    print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
