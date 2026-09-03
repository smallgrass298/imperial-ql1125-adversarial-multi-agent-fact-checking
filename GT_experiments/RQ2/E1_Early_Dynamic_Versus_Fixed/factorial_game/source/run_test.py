"""Run the one frozen V5 configuration on test; never selects a configuration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import joblib

from multiagent import common
from game_theory_experiments_v2.metrics import (
    class_balance_weights,
    role_evidence_metrics,
)

from .config import (
    ARTIFACT_DIR,
    DEFAULT_BUDGETS,
    PAYOFF_CANDIDATES,
    REPO_ROOT,
    RESULTS_DIR,
)
from .features import (
    adversary_context,
    proposer_context,
    structural_feature_dict,
)
from .judge import LinearReportScorer, decide
from .metrics import evaluate
from .outcomes import materialise
from .runtime import (
    generate_adversary,
    generate_blind_judge,
    generate_pair_judge,
    generate_proposer,
    split_path,
    write_json,
)
from .semantic import encode_context


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--embedding-projector", default=None)
    parser.add_argument("--tag", default="v5final")
    return parser.parse_args()


def main():
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    config = __import__("json").loads(
        (artifact_dir / "selected_config.json").read_text()
    )
    scorer_value = __import__("json").loads(
        (artifact_dir / "linear_report_scorer.json").read_text()
    )
    scorer = LinearReportScorer()
    scorer.weights = scorer_value["weights"]
    p_router = joblib.load(artifact_dir / "proposer_router.joblib")
    a_router = joblib.load(artifact_dir / "adversary_router.joblib")
    pairwise_selector = joblib.load(
        artifact_dir / "pairwise_report_selector.joblib"
    )
    needs_embedding = (
        config["feature_mode"] == "tfidf_structured_embedding"
    )
    if needs_embedding and not args.embedding_projector:
        raise ValueError("Selected configuration requires --embedding-projector")
    projector = (
        joblib.load(args.embedding_projector) if needs_embedding else None
    )

    rows = common.load_test_data(str(split_path(REPO_ROOT, "test")))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    model, tokenizer = common.load_model(args.model)
    generated = []

    def embedding(text):
        if projector is None:
            return None
        return projector.transform(encode_context(model, tokenizer, text))

    for index, row in enumerate(rows):
        blind = generate_blind_judge(
            model, tokenizer, row, DEFAULT_BUDGETS.blind_judge
        )
        p_context = proposer_context(row["statement"], row["numbered_ruling"])
        p_strategy, p_values = p_router.choose(
            p_context,
            structural_feature_dict(
                row["statement"], row["numbered_ruling"]
            ),
            embedding(p_context),
        )
        proposer = generate_proposer(
            model,
            tokenizer,
            row,
            p_strategy,
            DEFAULT_BUDGETS.proposer,
        )
        a_context = adversary_context(
            row["statement"], row["numbered_ruling"], proposer
        )
        a_strategy, a_values = a_router.choose(
            a_context,
            structural_feature_dict(
                row["statement"], row["numbered_ruling"], proposer
            ),
            embedding(a_context),
        )
        adversary = generate_adversary(
            model,
            tokenizer,
            row,
            proposer,
            a_strategy,
            DEFAULT_BUDGETS.adversary,
        )
        pair_judge = generate_pair_judge(
            model,
            tokenizer,
            row,
            proposer,
            adversary,
            blind,
            DEFAULT_BUDGETS.pair_judge,
        )
        gold_sets = row["gold_sets"]
        for role in (proposer, adversary, blind):
            role.update(
                role_evidence_metrics(role, gold_sets, row["kept_indices"])
            )
        rollout = {
            "index": index,
            "article_id": row["article_id"],
            "statement": row["statement"],
            "numbered_ruling": row["numbered_ruling"],
            "true_label": row["label"],
            "gold_evidence_sets": [sorted(value) for value in gold_sets],
            "visible_evidence_indices": sorted(row["kept_indices"]),
            "p_strategy": p_strategy,
            "a_strategy": a_strategy,
            "proposer": proposer,
            "adversary": adversary,
            "blind_judge": blind,
            "pair_judge": pair_judge,
            "p_strategy_values": p_values,
            "a_strategy_values": a_values,
        }
        decision = decide(
            rollout,
            scorer,
            config["decision_rule"],
            config["threshold"],
            pairwise_selector,
        )
        generated.append({**rollout, "decision": decision})
        print(
            f"{index + 1}/{len(rows)} P={p_strategy} A={a_strategy} "
            f"source={decision['source']}"
        )

    class_weights = class_balance_weights(
        [row["true_label"] for row in generated]
    )
    selected = []
    weights = PAYOFF_CANDIDATES[config["payoff"]]
    for row in generated:
        outcome = materialise(
            row,
            row["decision"],
            class_weights[row["true_label"]],
            weights,
        )
        selected.append({**row, "outcome": outcome})
    metrics = evaluate(selected)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(
        RESULTS_DIR / f"{args.tag}_test_records_A3-GT-v5.json",
        selected,
    )
    write_json(
        RESULTS_DIR / f"{args.tag}_test_summary_A3-GT-v5.json",
        {
            "config": "A3-GT-v5",
            "split": "test",
            "n": len(selected),
            "selected_configuration": config,
            "payoff_weights": asdict(weights),
            "linear_report_scorer": scorer.weights,
            "metrics": metrics,
            "configuration_was_selected_on_validation": True,
        },
    )
    print(metrics)


if __name__ == "__main__":
    main()
