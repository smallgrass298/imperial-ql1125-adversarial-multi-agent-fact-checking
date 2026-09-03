"""Generate the unchanged strong A3 Proposer exactly once per clean claim.

Each saved P report is the shared input for the matched A3 control and V13.
The public generation function has no gold/target parameter.  The command-line
driver attaches answer-key fields only after generation has returned, making
the information boundary executable rather than merely documented.

The same unmodified ``multiagent.agents.proposer_prompt`` is also used for
teacher-forced scoring of the three legal labels.  JSONL output is append-only
and safely resumable by ``rollout_id``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from multiagent import agents, common

from . import SCHEMA_VERSION
from .confidence import score_label_continuations
from .config import BUDGETS, SHARED_P_DIR
from .data import (
    EVIDENCE_FILTER_VERSION,
    SPLITS,
    default_split_paths,
    offline_targets,
    prepare_clean_splits,
    public_view,
    sha256_text,
)
from .parsing import parse_original_proposer


DEFAULT_DECODING = {
    "do_sample": False,
    "temperature": 1.0,
    "max_new_tokens": int(BUDGETS.proposer),
    "scan_from_end": False,
}


def _json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def proposer_contract_hashes() -> dict[str, str]:
    """Hashes proving which original A3 prompt and system message were used."""

    source = inspect.getsource(agents.proposer_prompt)
    module_path = Path(inspect.getsourcefile(agents.proposer_prompt) or agents.__file__)
    return {
        "system_message_sha256": sha256_text(agents.SYSTEM_MSG),
        "proposer_prompt_function_sha256": sha256_text(source),
        "proposer_prompt_module_sha256": hashlib.sha256(
            module_path.read_bytes()
        ).hexdigest(),
    }


def generate_shared_proposer(
    model: Any,
    tokenizer: Any,
    *,
    statement: str,
    numbered_ruling: str,
    visible_evidence_indices: Iterable[int],
    model_name: str,
    max_new_tokens: int = BUDGETS.proposer,
) -> dict[str, Any]:
    """Generate/parse one P report and score labels, using public inputs only.

    Do not add a gold label or gold evidence argument to this function.  Its
    narrow signature is checked by tests and :mod:`preflight`.
    """

    prompt = agents.proposer_prompt(str(statement), str(numbered_ruling))
    decoding = {
        "do_sample": False,
        "temperature": 1.0,
        "max_new_tokens": int(max_new_tokens),
        "scan_from_end": False,
    }
    started = time.time()
    raw, prompt_tokens, generated_tokens = common.generate(
        model,
        tokenizer,
        agents.SYSTEM_MSG,
        [{"role": "user", "content": prompt}],
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        temperature=1.0,
    )
    generation_latency = float(time.time() - started)
    proposer = parse_original_proposer(raw, visible_evidence_indices)
    proposer.update(
        {
            "prompt_tokens": int(prompt_tokens),
            "generated_tokens": int(generated_tokens),
            "latency_s": generation_latency,
        }
    )
    if not proposer["parsed_ok"]:
        raise RuntimeError(
            "unchanged strong P produced a non-executable report; refusing "
            "to alter, default, or silently drop it. Reasons: "
            + "; ".join(proposer.get("protocol_failure_reasons", []))
        )

    score_started = time.time()
    confidence = score_label_continuations(
        model,
        tokenizer,
        prompt,
        system_message=agents.SYSTEM_MSG,
        temperature=1.0,
    )
    confidence["latency_s"] = float(time.time() - score_started)

    prompt_hash = sha256_text(prompt)
    if confidence.get("prompt_sha256") != prompt_hash:
        raise RuntimeError("teacher-forced scores were not computed from the P prompt")
    report_hash = sha256_text(raw)
    return {
        "proposer": proposer,
        # Stable top-level names are retained for the two independent
        # downstream collectors; the richer canonical copy remains in hashes.
        "label_confidence": confidence,
        "confidence": confidence,
        "model": str(model_name),
        "decoding": decoding,
        "p_prompt_hash": prompt_hash,
        "p_report_hash": report_hash,
        "hashes": {
            **proposer_contract_hashes(),
            "proposer_prompt_sha256": prompt_hash,
            "p_report_sha256": report_hash,
            "parsed_p_report_sha256": _json_sha256(
                {
                    "label": proposer["label"],
                    "evidence": proposer["evidence"],
                    "reason": proposer["reason"],
                }
            ),
        },
        "information_policy": {
            "generation_sees_gold": False,
            "teacher_forced_scoring_sees_gold": False,
            "original_a3_proposer_prompt_unchanged": True,
            "proposer_generated_once": True,
        },
    }


def public_generation_parameters() -> tuple[str, ...]:
    """Expose the information-boundary signature for tests and preflight."""

    return tuple(inspect.signature(generate_shared_proposer).parameters)


def attach_offline_targets(
    generation_record: Mapping[str, Any], targets: Mapping[str, Any]
) -> dict[str, Any]:
    """Attach targets after the gold-free generator has completed."""

    record = copy.deepcopy(dict(generation_record))
    if "offline_targets" in record:
        raise ValueError("generation record already contains offline targets")
    record["offline_targets"] = {
        "true_label": int(targets["true_label"]),
        "gold_evidence_sets": [
            [int(value) for value in values]
            for values in targets["gold_evidence_sets"]
        ],
    }
    # These compatibility projections are still attached only here, after the
    # gold-free generation function has returned.  Matched-A3 and GT collectors
    # already require these conventional names for offline materialisation.
    record["true_label"] = int(record["offline_targets"]["true_label"])
    record["gold_evidence_sets"] = copy.deepcopy(
        record["offline_targets"]["gold_evidence_sets"]
    )
    record["information_policy"] = {
        **record.get("information_policy", {}),
        "targets_attached_only_after_generation": True,
    }
    return record


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def _completed_ids(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for row in rows:
        rollout_id = str(row.get("rollout_id", ""))
        if not rollout_id:
            raise ValueError("existing shared-P row has no rollout_id")
        if rollout_id in ids:
            raise ValueError(f"duplicate existing rollout_id {rollout_id}")
        ids.add(rollout_id)
    return ids


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _rollout_id(split: str, claim_key: str) -> str:
    return f"v13:shared-p:{split}:{claim_key}"


def _validate_existing(
    existing: Iterable[Mapping[str, Any]],
    *,
    split: str,
    model_name: str,
    decoding: Mapping[str, Any],
    source_sha256: str,
) -> None:
    contract = proposer_contract_hashes()
    for row in existing:
        if str(row.get("split")) != split:
            raise ValueError("cannot resume a shared-P file containing another split")
        if str(row.get("model")) != str(model_name):
            raise ValueError("cannot resume shared-P collection with a different model")
        if row.get("evidence_filter_version") != EVIDENCE_FILTER_VERSION:
            raise ValueError(
                "cannot resume shared-P collection after the evidence filter changed"
            )
        if dict(row.get("decoding") or {}) != dict(decoding):
            raise ValueError("cannot resume shared-P collection with different decoding")
        hashes = row.get("hashes") or {}
        if hashes.get("source_file_sha256") != source_sha256:
            raise ValueError("cannot resume after the source TSV changed")
        for key, expected in contract.items():
            if hashes.get(key) != expected:
                raise ValueError("cannot resume after the original A3 P contract changed")
        proposer = row.get("proposer") or {}
        raw_hash = sha256_text(proposer.get("raw_output", ""))
        declared_hash = row.get("p_report_hash") or hashes.get("p_report_sha256")
        if not declared_hash or raw_hash != declared_hash:
            raise ValueError("cannot resume a corrupted shared-P report")
        if not proposer.get("parsed_ok"):
            raise ValueError("cannot resume a non-executable shared-P report")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = default_split_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--train-tsv", default=str(defaults["train"]))
    parser.add_argument("--valid-tsv", default=str(defaults["valid"]))
    parser.add_argument("--test-tsv", default=str(defaults["test"]))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=BUDGETS.proposer)
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    if args.max_samples is not None and args.max_samples < 0:
        raise ValueError("max-samples must be non-negative")
    if args.max_new_tokens < 1:
        raise ValueError("max-new-tokens must be positive")

    paths = {
        "train": Path(args.train_tsv),
        "valid": Path(args.valid_tsv),
        "test": Path(args.test_tsv),
    }
    clean, audit = prepare_clean_splits(paths)
    candidates = clean[args.split]
    if args.max_samples is not None:
        candidates = candidates[: args.max_samples]
    shard_rows = [
        row
        for position, row in enumerate(candidates)
        if position % args.num_shards == args.shard_index
    ]
    output = Path(
        args.output
        or SHARED_P_DIR
        / f"{args.split}_shard{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl"
    )
    existing = _load_jsonl(output)
    completed = _completed_ids(existing)
    target_ids = {
        _rollout_id(args.split, row["claim_key"]) for row in shard_rows
    }
    unexpected = completed - target_ids
    if unexpected:
        raise ValueError(
            f"resume file contains {len(unexpected)} rows outside this shard"
        )
    decoding = {
        **DEFAULT_DECODING,
        "max_new_tokens": int(args.max_new_tokens),
    }
    source_sha = audit["sources"][args.split]["sha256"]
    _validate_existing(
        existing,
        split=args.split,
        model_name=args.model,
        decoding=decoding,
        source_sha256=source_sha,
    )
    missing = [
        row
        for row in shard_rows
        if _rollout_id(args.split, row["claim_key"]) not in completed
    ]
    print(
        f"V13 shared P split={args.split} "
        f"shard={args.shard_index}/{args.num_shards} "
        f"claims={len(shard_rows)} completed={len(completed)} missing={len(missing)}",
        flush=True,
    )

    model = tokenizer = None
    if missing:
        model, tokenizer = common.load_model(args.model)
    started = time.time()
    for position, source_row in enumerate(missing, 1):
        public = public_view(source_row)
        generated = generate_shared_proposer(
            model,
            tokenizer,
            statement=public["statement"],
            numbered_ruling=public["numbered_ruling"],
            visible_evidence_indices=public["visible_evidence_indices"],
            model_name=args.model,
            max_new_tokens=args.max_new_tokens,
        )
        record = {
            "schema_version": SCHEMA_VERSION,
            "record_type": "shared_strong_a3_proposer",
            "rollout_id": _rollout_id(args.split, public["claim_key"]),
            **public,
            **generated,
        }
        record["hashes"] = {
            **record["hashes"],
            "source_file_sha256": public["source_file_sha256"],
            "source_row_sha256": public["source_row_sha256"],
        }
        # Attach evaluation targets after generation.
        record = attach_offline_targets(record, offline_targets(source_row))
        _append_jsonl(output, record)
        completed.add(record["rollout_id"])
        print(
            f"generated {position}/{len(missing)} clean_index={public['clean_index']} "
            f"elapsed={(time.time() - started) / 3600:.2f}h",
            flush=True,
        )

    observed = len(target_ids & completed)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "shared_strong_a3_proposer_manifest",
        "split": args.split,
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "claims": len(shard_rows),
        "observed": observed,
        "complete": observed == len(shard_rows),
        "model": args.model,
        "decoding": decoding,
        "source": audit["sources"][args.split],
        "proposer_contract_hashes": proposer_contract_hashes(),
        "data_audit": {
            "split": audit["splits"][args.split],
            "cross_split_overlap": audit["cross_split_overlap"],
            "clean_cross_split_overlap": audit["clean_cross_split_overlap"],
        },
        "generation_sees_gold": False,
        "targets_attached_offline_after_generation": True,
        "proposer_generated_once_per_clean_claim": True,
        "teacher_forced_labels": ["True", "Half-True", "False"],
        "evidence_filter_version": EVIDENCE_FILTER_VERSION,
    }
    _write_json(output.with_suffix(".manifest.json"), manifest)
    if not manifest["complete"]:
        raise RuntimeError(f"Incomplete shared P shard {observed}/{len(shard_rows)}")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_DECODING",
    "attach_offline_targets",
    "generate_shared_proposer",
    "proposer_contract_hashes",
    "public_generation_parameters",
]
