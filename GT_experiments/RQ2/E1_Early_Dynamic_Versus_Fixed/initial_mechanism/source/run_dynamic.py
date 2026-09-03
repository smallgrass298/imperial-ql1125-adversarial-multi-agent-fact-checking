"""Run the trained contextual A3-GT-v4 policy on validation or test."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from multiagent import common

from game_theory_experiments_v2.metrics import (
    aggregate_game_metrics,
    class_balance_weights,
    role_evidence_metrics,
)

from .config import (
    ARTIFACT_DIR,
    DEFAULT_BUDGETS,
    REPO_ROOT,
    RESULTS_DIR,
    V4_PAYOFF_WEIGHTS,
)
from .features import (
    adversary_context,
    linear_report_features,
    proposer_context,
)
from .linear_judge import LinearJudge
from .rewards import materialise_outcome
from .router import StrategyValueRouter
from .runtime import (
    generate_adversary,
    generate_judge,
    generate_proposer,
    split_path,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("train", "valid", "test"), default="valid"
    )
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--tag", default="v4dynamic")
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--max-tok-proposer", type=int, default=DEFAULT_BUDGETS.proposer)
    parser.add_argument("--max-tok-adversary", type=int, default=DEFAULT_BUDGETS.adversary)
    parser.add_argument("--max-tok-judge", type=int, default=DEFAULT_BUDGETS.judge)
    return parser.parse_args()


def task_record(record):
    return {
        key: record[key]
        for key in (
            "true_label",
            "pred_label",
            "parsed_ok",
            "ev_prec",
            "ev_rec",
            "ev_f1",
            "fever_ok",
            "prompt_tokens",
            "gen_tokens",
            "llm_calls",
            "latency_s",
        )
    }


def selection_summary(records):
    p_counts = Counter(record["p_strategy"] for record in records)
    a_counts = Counter(record["a_strategy"] for record in records)
    source_counts = Counter(
        record["judge"]["decision_source"] for record in records
    )
    return {
        "proposer_strategy_counts": dict(p_counts),
        "adversary_strategy_counts": dict(a_counts),
        "judge_source_counts": dict(source_counts),
        "adversary_protocol_valid_rate": (
            sum(record["adversary"]["protocol_valid"] for record in records)
            / len(records)
            if records
            else None
        ),
        "mean_judge_score_margin": (
            sum(record["judge"]["score_margin"] for record in records)
            / len(records)
            if records
            else None
        ),
        "mean_selected_p_expected_utility": (
            sum(record["p_selected_expected_utility"] for record in records)
            / len(records)
            if records
            else None
        ),
        "mean_selected_a_expected_utility": (
            sum(record["a_selected_expected_utility"] for record in records)
            / len(records)
            if records
            else None
        ),
    }


def main():
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    p_router = StrategyValueRouter.load(
        artifact_dir / "proposer_router.joblib"
    )
    a_router = StrategyValueRouter.load(
        artifact_dir / "adversary_router.joblib"
    )
    linear_judge = LinearJudge.load(
        artifact_dir / "linear_judge.json"
    )

    rows = common.load_test_data(str(split_path(REPO_ROOT, args.split)))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    class_weights = class_balance_weights([row["label"] for row in rows])
    model, tokenizer = common.load_model(args.model)
    records = []
    start = time.time()

    for index, row in enumerate(rows):
        p_context = proposer_context(
            row["statement"], row["numbered_ruling"]
        )
        p_strategy, p_values = p_router.choose(p_context)
        proposer = generate_proposer(
            model,
            tokenizer,
            row,
            p_strategy,
            args.max_tok_proposer,
        )
        proposer.update(
            role_evidence_metrics(
                proposer, row["gold_sets"], row["kept_indices"]
            )
        )

        a_context = adversary_context(
            row["statement"], row["numbered_ruling"], proposer
        )
        a_strategy, a_values = a_router.choose(a_context)
        adversary = generate_adversary(
            model,
            tokenizer,
            row,
            proposer,
            a_strategy,
            args.max_tok_adversary,
        )
        adversary.update(
            role_evidence_metrics(
                adversary, row["gold_sets"], row["kept_indices"]
            )
        )
        assessment = generate_judge(
            model,
            tokenizer,
            row,
            proposer,
            adversary,
            args.max_tok_judge,
        )
        p_features = linear_report_features(
            proposer, assessment["scores"]["P"]
        )
        a_features = linear_report_features(
            adversary, assessment["scores"]["A"]
        )
        decision = linear_judge.decide(
            proposer,
            adversary,
            assessment,
            p_features,
            a_features,
        )
        rollout = {
            "proposer": proposer,
            "adversary": adversary,
            "judge_assessment": assessment,
            "true_label": row["label"],
            "gold_evidence_sets": [
                sorted(value) for value in row["gold_sets"]
            ],
            "visible_evidence_indices": sorted(row["kept_indices"]),
        }
        outcome = materialise_outcome(
            rollout,
            decision,
            class_weight=class_weights[row["label"]],
        )
        judge = outcome["judge"]
        record = {
            "index": index,
            "article_id": row["article_id"],
            "statement": row["statement"],
            "split": args.split,
            "config": "A3-GT-v4",
            "true_label": row["label"],
            "true_label_name": common.TARGET_NAMES[row["label"]],
            "gold_evidence_sets": [
                sorted(value) for value in row["gold_sets"]
            ],
            "visible_evidence_indices": sorted(row["kept_indices"]),
            "p_strategy": p_strategy,
            "a_strategy": a_strategy,
            "p_strategy_values": p_values,
            "a_strategy_values": a_values,
            "p_selected_expected_utility": p_values[p_strategy],
            "a_selected_expected_utility": a_values[a_strategy],
            "proposer": proposer,
            "adversary": adversary,
            "judge_assessment": assessment,
            "judge_linear_features": {
                "P": p_features,
                "A": a_features,
            },
            "judge": judge,
            "events": outcome["events"],
            "pred_label": judge["label"],
            "pred_evidence": judge["evidence"],
            "parsed_ok": judge["parsed_ok"],
            "ev_prec": judge["evidence_precision"],
            "ev_rec": judge["evidence_recall"],
            "ev_f1": judge["evidence_f1"],
            "fever_ok": outcome["fever_ok"],
            "llm_calls": 3,
            "prompt_tokens": outcome["prompt_tokens"],
            "gen_tokens": outcome["gen_tokens"],
            "total_tokens": outcome["total_tokens"],
            "latency_s": outcome["latency_s"],
            "payoffs": outcome["payoffs"],
        }
        records.append(record)
        elapsed = time.time() - start
        remaining = elapsed / (index + 1) * (len(rows) - index - 1)
        print(
            f"[A3-GT-v4] {index + 1}/{len(rows)} "
            f"P={p_strategy} A={a_strategy} source={decision['source']} "
            f"elapsed={elapsed:.0f}s remaining≈{remaining:.0f}s"
        )

    stem = f"{args.tag}_" if args.tag else ""
    records_path = (
        RESULTS_DIR / f"{stem}{args.split}_records_A3-GT-v4.json"
    )
    summary_path = (
        RESULTS_DIR / f"{stem}{args.split}_summary_A3-GT-v4.json"
    )
    write_json(records_path, records)
    summary = {
        "config": "A3-GT-v4",
        "split": args.split,
        "model": args.model,
        "n": len(records),
        "artifact_dir": str(artifact_dir),
        "generation_budgets": {
            "proposer": args.max_tok_proposer,
            "adversary": args.max_tok_adversary,
            "judge": args.max_tok_judge,
        },
        "payoff_weights": asdict(V4_PAYOFF_WEIGHTS),
        "linear_judge": {
            "weights": linear_judge.weights,
            "threshold": linear_judge.threshold,
        },
        "task_metrics": common.evaluate(
            [task_record(record) for record in records],
            f"A3-GT-v4 ({args.split})",
        ),
        "game_metrics": aggregate_game_metrics(records),
        "selection_metrics": selection_summary(records),
    }
    write_json(summary_path, summary)
    print(f"Records: {records_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
