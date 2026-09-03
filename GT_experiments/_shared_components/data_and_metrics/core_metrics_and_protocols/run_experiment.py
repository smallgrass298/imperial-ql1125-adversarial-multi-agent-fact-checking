"""Run the original A3 control and the action-consistent A3-GT-v2 treatment.

Run from the repository root:

    python -m game_theory_experiments_v2.run_experiment \
        --config both --split test --tag v2finaltest
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from multiagent import agents as legacy_prompts
from multiagent import common

from . import prompts as v2_prompts
from .metrics import (
    action_from_labels,
    aggregate_game_metrics,
    class_balance_weights,
    compute_payoffs,
    fever_correct,
    game_events,
    role_evidence_metrics,
    structural_action_valid,
)


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
RESULTS_DIR = PACKAGE_DIR / "results"
CONFIGS = ("A3", "A3-GT-v2")


def extract_field(text: str, field: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(field)}\s*:\s*(.*?)\s*$", re.I | re.M)
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def extract_reason(text: str) -> str:
    reason = extract_field(text, "REASON")
    return reason[:500] if reason else text.strip()[:500]


def agent_turn(model, tokenizer, system_msg, prompt, role, max_tokens):
    start = time.time()
    raw, prompt_tokens, generated_tokens = common.generate(
        model,
        tokenizer,
        system_msg,
        [{"role": "user", "content": prompt}],
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
    )
    latency = time.time() - start
    label = common.parse_label(raw, scan_from_end=False)
    return {
        "role": role,
        "raw_output": raw,
        "label": label,
        "evidence": sorted(common.parse_evidence_indices(raw)),
        "reason": extract_reason(raw),
        "action": "",
        "action_source": "",
        "evidence_issue": extract_field(raw, "EVIDENCE_ISSUE").upper(),
        "target_component": extract_field(raw, "TARGET_COMPONENT"),
        "parsed_ok": label != -1,
        "prompt_tokens": int(prompt_tokens),
        "generated_tokens": int(generated_tokens),
        "latency_s": float(latency),
    }


def run_claim(model, tokenizer, row, config, budgets):
    # Both systems use the exact original A3 Proposer.
    proposer_prompt = legacy_prompts.proposer_prompt(
        row["statement"], row["numbered_ruling"]
    )
    proposer = agent_turn(
        model,
        tokenizer,
        legacy_prompts.SYSTEM_MSG,
        proposer_prompt,
        "Proposer",
        budgets["proposer"],
    )
    proposer_block = legacy_prompts.format_block(
        "Proposer",
        proposer["label"],
        set(proposer["evidence"]),
        proposer["reason"],
        common.TARGET_NAMES,
    )

    if config == "A3":
        adversary_prompt = legacy_prompts.adversary_prompt(
            row["statement"], row["numbered_ruling"], proposer_block
        )
        adversary = agent_turn(
            model,
            tokenizer,
            legacy_prompts.SYSTEM_MSG,
            adversary_prompt,
            "Adversary",
            budgets["adversary"],
        )
        adversary["action"] = action_from_labels(
            proposer["label"], adversary["label"]
        )
        adversary["action_source"] = "derived_from_verdict_relation"
        adversary["evidence_issue"] = "NOT_RECORDED"
        adversary["target_component"] = "NOT_RECORDED"
        adversary["structural_action_valid"] = None
        adversary_block = legacy_prompts.format_block(
            "Adversary",
            adversary["label"],
            set(adversary["evidence"]),
            adversary["reason"],
            common.TARGET_NAMES,
        )
    else:
        adversary_prompt = v2_prompts.adversary_prompt(
            row["statement"], row["numbered_ruling"], proposer_block
        )
        adversary = agent_turn(
            model,
            tokenizer,
            v2_prompts.SYSTEM_MSG,
            adversary_prompt,
            "Adversary",
            budgets["adversary"],
        )
        adversary["action"] = action_from_labels(
            proposer["label"], adversary["label"]
        )
        adversary["action_source"] = "derived_from_verdict_relation"
        if adversary["evidence_issue"] not in {"YES", "NO"}:
            adversary["evidence_issue"] = "UNKNOWN"
        if adversary["action"] == "CONFIRM":
            adversary["target_component"] = "NONE"
        adversary["structural_action_valid"] = structural_action_valid(
            adversary, row["kept_indices"]
        )
        # Keep the Judge-facing transcript identical to original A3.  The new
        # action/evidence-issue fields are logged for offline analysis but are
        # not allowed to bias the fixed Judge mechanism.
        adversary_block = legacy_prompts.format_block(
            "Adversary",
            adversary["label"],
            set(adversary["evidence"]),
            adversary["reason"],
            common.TARGET_NAMES,
        )

    # Both systems use the exact original A3 Judge instructions.  Only the
    # treatment transcript exposes action/evidence-issue fields.
    judge_prompt = legacy_prompts.judge_prompt(
        row["statement"],
        row["numbered_ruling"],
        proposer_block + "\n\n" + adversary_block,
    )
    judge = agent_turn(
        model,
        tokenizer,
        legacy_prompts.SYSTEM_MSG,
        judge_prompt,
        "Judge",
        budgets["judge"],
    )

    fallback_used = judge["label"] == -1
    if fallback_used:
        judge["label"] = proposer["label"]
        judge["evidence"] = list(proposer["evidence"])
    return proposer, adversary, judge, fallback_used


def split_path(split: str):
    return REPO_ROOT / "data" / f"politihop_{split}.tsv"


def to_native(value):
    return common.to_native(value)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_native(value), handle, indent=2, ensure_ascii=False)


def evaluate_config(records, config, split):
    task_records = [
        {
            "true_label": record["true_label"],
            "pred_label": record["pred_label"],
            "parsed_ok": record["parsed_ok"],
            "ev_prec": record["ev_prec"],
            "ev_rec": record["ev_rec"],
            "ev_f1": record["ev_f1"],
            "fever_ok": record["fever_ok"],
            "prompt_tokens": record["prompt_tokens"],
            "gen_tokens": record["gen_tokens"],
            "llm_calls": record["llm_calls"],
            "latency_s": record["latency_s"],
        }
        for record in records
    ]
    return {
        "task_metrics": common.evaluate(task_records, f"{config} ({split})"),
        "game_metrics": aggregate_game_metrics(records),
    }


def run_config(
    model,
    tokenizer,
    rows,
    config,
    split,
    tag,
    budgets,
    cost_reference,
    model_name,
):
    class_weights = class_balance_weights([row["label"] for row in rows])
    records = []
    start = time.time()
    for index, row in enumerate(rows):
        proposer, adversary, judge, fallback_used = run_claim(
            model, tokenizer, row, config, budgets
        )
        for role in (proposer, adversary, judge):
            role.update(
                role_evidence_metrics(
                    role, row["gold_sets"], row["kept_indices"]
                )
            )

        events = game_events(
            proposer["label"],
            adversary["label"],
            judge["label"],
            row["label"],
            adversary["action"],
            adversary["evidence_issue"],
        )
        total_prompt = sum(
            role["prompt_tokens"] for role in (proposer, adversary, judge)
        )
        total_generated = sum(
            role["generated_tokens"] for role in (proposer, adversary, judge)
        )
        total_latency = sum(
            role["latency_s"] for role in (proposer, adversary, judge)
        )
        final_label = judge["label"] if judge["label"] in {0, 1, 2} else 2
        fever_ok = fever_correct(
            final_label, row["label"], judge["evidence"], row["gold_sets"]
        )
        record = {
            "index": index,
            "article_id": row["article_id"],
            "statement": row["statement"],
            "split": split,
            "config": config,
            "true_label": row["label"],
            "true_label_name": common.TARGET_NAMES[row["label"]],
            "gold_evidence_sets": [
                sorted(gold_set) for gold_set in row["gold_sets"]
            ],
            "visible_evidence_indices": sorted(row["kept_indices"]),
            "proposer": proposer,
            "adversary": adversary,
            "judge": judge,
            "events": events,
            "judge_fallback_used": fallback_used,
            "pred_label": final_label,
            "parsed_ok": judge["parsed_ok"] and not fallback_used,
            "pred_evidence": sorted(judge["evidence"]),
            "ev_prec": judge["evidence_precision"],
            "ev_rec": judge["evidence_recall"],
            "ev_f1": judge["evidence_f1"],
            "fever_ok": fever_ok,
            "llm_calls": 3,
            "prompt_tokens": total_prompt,
            "gen_tokens": total_generated,
            "total_tokens": total_prompt + total_generated,
            "latency_s": total_latency,
        }
        record["payoffs"] = compute_payoffs(
            record,
            class_weight=class_weights[row["label"]],
            cost_reference_tokens=cost_reference,
        )
        records.append(record)

        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            elapsed = time.time() - start
            remaining = elapsed / (index + 1) * (len(rows) - index - 1)
            print(
                f"[{config}] {index + 1}/{len(rows)} | "
                f"elapsed={elapsed:.0f}s | remaining≈{remaining:.0f}s"
            )

    stem = f"{tag}_" if tag else ""
    record_path = RESULTS_DIR / f"{stem}{split}_records_{config}.json"
    summary_path = RESULTS_DIR / f"{stem}{split}_summary_{config}.json"
    write_json(record_path, records)
    summary = {
        "config": config,
        "split": split,
        "model": model_name,
        "n": len(records),
        "budgets": budgets,
        "cost_reference_tokens": cost_reference,
        **evaluate_config(records, config, split),
    }
    write_json(summary_path, summary)
    print(f"Records: {record_path}")
    print(f"Summary: {summary_path}")
    return record_path, summary_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", choices=("A3", "A3-GT-v2", "both"), default="both"
    )
    parser.add_argument(
        "--split", choices=("train", "valid", "test"), default="valid"
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--tag", default="")
    parser.add_argument("--max-tok-proposer", type=int, default=220)
    parser.add_argument("--max-tok-adversary", type=int, default=260)
    parser.add_argument("--max-tok-judge", type=int, default=260)
    parser.add_argument("--cost-reference-tokens", type=float, default=4000.0)
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = split_path(args.split)
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    rows = common.load_test_data(str(data_path))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    budgets = {
        "proposer": args.max_tok_proposer,
        "adversary": args.max_tok_adversary,
        "judge": args.max_tok_judge,
    }
    print(
        f"Split={args.split} | samples={len(rows)} | model={args.model} | "
        f"output={RESULTS_DIR}"
    )
    model, tokenizer = common.load_model(args.model)
    configs = CONFIGS if args.config == "both" else (args.config,)
    outputs = [
        run_config(
            model,
            tokenizer,
            rows,
            config,
            args.split,
            args.tag,
            budgets,
            args.cost_reference_tokens,
            args.model,
        )
        for config in configs
    ]
    stem = f"{args.tag}_" if args.tag else ""
    write_json(
        RESULTS_DIR / f"{stem}{args.split}_run_manifest.json",
        {
            "model": args.model,
            "split": args.split,
            "configs": list(configs),
            "n": len(rows),
            "budgets": budgets,
            "outputs": [[str(path) for path in pair] for pair in outputs],
        },
    )


if __name__ == "__main__":
    main()
