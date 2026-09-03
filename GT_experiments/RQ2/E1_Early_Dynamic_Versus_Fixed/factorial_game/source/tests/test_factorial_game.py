from __future__ import annotations

import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from game_theory_experiments_v5_full.collect_full import full_pairs
from game_theory_experiments_v5_full.config import (
    ADVERSARY_STRATEGIES,
    PROPOSER_STRATEGIES,
)
from game_theory_experiments_v5_full.features import (
    structural_feature_dict,
)
from game_theory_experiments_v5_full.judge import (
    PairwiseReportSelector,
    decide,
)
from game_theory_experiments_v5_full.merge_shards import validate
from game_theory_experiments_v5_full.outcomes import compute_separated_payoffs
from game_theory_experiments_v5_full.prompts import (
    P2_FORMAT,
    PROPOSER_POLICY,
    adversary_prompt,
    blind_judge_prompt,
    pair_judge_prompt,
)
from game_theory_experiments_v2.metrics import PayoffWeights
from game_theory_experiments_v5_full.router import (
    PairwiseStrategyRouter,
    StrategyRouter,
)
from game_theory_experiments_v5_full.semantic import encode_context


class DummyScorer:
    def score(self, features):
        return float(features["grounding"])


def role(label, grounding):
    return {
        "label": label,
        "evidence": [0],
        "reason": "reason",
        "parsed_ok": True,
        "generated_tokens": 10,
        "invalid_citations": {"rate": 0.0, "count": 0, "indices": []},
        "_grounding": grounding,
    }


def decision_record(p_label=0, a_label=2):
    return {
        "proposer": role(p_label, 0.8),
        "adversary": {
            **role(a_label, 0.7),
            "action": "CHALLENGE",
            "protocol_valid": True,
        },
        "blind_judge": role(1, 0.9),
        "pair_judge": {
            "scores": {
                "P": {
                    "grounding": 3.2,
                    "coverage": 2,
                    "label_reason": 2,
                    "citation_quality": 2,
                    "core_fact": 2,
                },
                "A": {
                    "grounding": 2.8,
                    "coverage": 2,
                    "label_reason": 2,
                    "citation_quality": 2,
                    "core_fact": 2,
                },
                "B": {
                    "grounding": 3.6,
                    "coverage": 2,
                    "label_reason": 2,
                    "citation_quality": 2,
                    "core_fact": 2,
                },
            },
            "pair_aware_label": 2,
            "pair_aware_evidence": [0],
            "pair_aware_reason": "pair",
            "prompt_tokens": 10,
            "generated_tokens": 10,
            "latency_s": 0.1,
        },
    }


class TestFullCollection(unittest.TestCase):
    def test_full_pairs_are_exactly_four_by_four(self):
        pairs = full_pairs()
        self.assertEqual(len(pairs), 16)
        self.assertEqual(
            set(pairs),
            set(
                (p, a)
                for p in PROPOSER_STRATEGIES
                for a in ADVERSARY_STRATEGIES
            ),
        )

    def test_merge_validation_rejects_incomplete_claim(self):
        records = []
        for p, a in full_pairs()[:-1]:
            records.append(
                {
                    "rollout_id": f"train:0:{p}:{a}",
                    "index": 0,
                    "p_strategy": p,
                    "a_strategy": a,
                    "blind_judge": {"label": 0},
                }
            )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            validate(records, 1)

    def test_merge_validation_accepts_complete_claim(self):
        records = []
        for p, a in full_pairs():
            records.append(
                {
                    "rollout_id": f"train:0:{p}:{a}",
                    "index": 0,
                    "p_strategy": p,
                    "a_strategy": a,
                    "blind_judge": {"label": 0},
                }
            )
        self.assertEqual(len(validate(records, 1)), 16)


class TestInformationBoundary(unittest.TestCase):
    def test_blind_prompt_contains_no_reports_or_gold(self):
        prompt = blind_judge_prompt("claim", "[0] evidence")
        lowered = prompt.lower()
        self.assertNotIn("proposer report:", lowered)
        self.assertNotIn("adversary report:", lowered)
        self.assertNotIn("gold label", lowered)

    def test_pair_prompt_names_pair_aware_verdict(self):
        prompt = pair_judge_prompt(
            "claim", "[0] evidence", "P", "A", "B"
        )
        self.assertIn("PAIR_AWARE_VERDICT", prompt)
        self.assertIn("B_GROUNDING", prompt)

    def test_evidence_format_allows_one_decisive_sentence(self):
        self.assertIn("1-6", P2_FORMAT)
        self.assertNotIn("3-6", P2_FORMAT)
        self.assertIn("1-3", PROPOSER_POLICY["PS-DIRECT"])

    def test_boundary_adversary_checks_scope_and_missing_components(self):
        prompt = adversary_prompt(
            "AS-BOUNDARY",
            "claim",
            "[0] evidence",
            "P report",
        ).lower()
        self.assertIn("separately checkable components", prompt)
        self.assertIn("omitted", prompt)
        self.assertIn("scope words", prompt)


class TestFeatures(unittest.TestCase):
    def test_structural_features_are_gold_free_and_numeric(self):
        values = structural_feature_dict(
            "All three people caused the change in 2020.",
            "[0] Evidence one.\n[1] Evidence two.",
        )
        self.assertGreater(values["numbers"], 0)
        self.assertEqual(values["quantifier"], 1.0)
        self.assertEqual(values["causal"], 1.0)
        self.assertTrue(all(isinstance(value, float) for value in values.values()))


class TestRouters(unittest.TestCase):
    def examples(self):
        rows = []
        for index in range(24):
            context = "date number" if index % 2 == 0 else "causal chain"
            preferred = "S-A" if index % 2 == 0 else "S-B"
            for strategy in ("S-A", "S-B"):
                rows.append(
                    {
                        "group": str(index),
                        "context": context,
                        "features": {"even": float(index % 2 == 0)},
                        "strategy": strategy,
                        "target": 1.0 if strategy == preferred else 0.0,
                        "weight": 1.0,
                    }
                )
        return rows

    def test_relative_router_learns_context_difference(self):
        router = StrategyRouter(
            ("S-A", "S-B"),
            mode="relative",
            max_features=50,
        ).fit(self.examples())
        self.assertEqual(
            router.choose("date number", {"even": 1.0})[0], "S-A"
        )
        self.assertEqual(
            router.choose("causal chain", {"even": 0.0})[0], "S-B"
        )

    def test_pairwise_router_learns_context_difference(self):
        router = PairwiseStrategyRouter(
            ("S-A", "S-B"), max_features=50
        ).fit(self.examples())
        self.assertEqual(
            router.choose("date number", {"even": 1.0})[0], "S-A"
        )
        self.assertEqual(
            router.choose("causal chain", {"even": 0.0})[0], "S-B"
        )


class TestJudgeRules(unittest.TestCase):
    def test_blind_is_used_for_close_disagreement(self):
        result = decide(
            decision_record(),
            DummyScorer(),
            rule="blind_close",
            threshold=0.2,
        )
        self.assertEqual(result["source"], "B")
        self.assertEqual(result["label"], 1)

    def test_three_way_uses_highest_report_score(self):
        result = decide(
            decision_record(),
            DummyScorer(),
            rule="three_way",
            threshold=0.0,
        )
        self.assertEqual(result["source"], "B")

    def test_pairwise_selector_learns_feature_preference(self):
        rows = []
        for index in range(20):
            p_grounding = 0.9 if index % 2 == 0 else 0.1
            a_grounding = 1.0 - p_grounding
            p_features = {
                name: (p_grounding if name == "grounding" else 0.5)
                for name in (
                    "grounding",
                    "coverage",
                    "label_reason",
                    "citation_quality",
                    "core_fact",
                    "citation_validity",
                    "evidence_focus",
                    "efficiency",
                )
            }
            a_features = {
                **p_features,
                "grounding": a_grounding,
            }
            rows.append(
                {
                    "p_features": p_features,
                    "a_features": a_features,
                    "p_target": p_grounding,
                    "a_target": a_grounding,
                }
            )
        selector = PairwiseReportSelector().fit(rows)
        self.assertGreater(
            selector.p_probability(
                rows[0]["p_features"], rows[0]["a_features"]
            ),
            0.5,
        )


class TestSeparatedCosts(unittest.TestCase):
    def payoff_record(self, p_tokens=130, a_tokens=160):
        proposer = {
            "label": 0,
            "evidence_precision": 1.0,
            "evidence_recall": 1.0,
            "invalid_citations": {"rate": 0.0},
            "generated_tokens": p_tokens,
        }
        adversary = {"label": 0, "generated_tokens": a_tokens}
        judge = {
            "label": 0,
            "evidence_precision": 1.0,
            "evidence_recall": 1.0,
        }
        events = {
            "valid_correction": False,
            "correct_confirmation": True,
            "baseless_challenge": False,
            "missed_error": False,
            "ineffective_challenge": False,
        }
        return {
            "proposer": proposer,
            "adversary": adversary,
            "judge": judge,
            "true_label": 0,
            "events": events,
            "fever_ok": True,
            "total_tokens": p_tokens + a_tokens + 1000,
        }

    def judge_role(self, prompt_tokens=400, generated_tokens=100):
        return {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
        }

    def compute(self, p_tokens=130, a_tokens=160, pair_prompt=400):
        return compute_separated_payoffs(
            self.payoff_record(p_tokens, a_tokens),
            self.judge_role(),
            self.judge_role(pair_prompt, 100),
            class_weight=1.0,
            weights=PayoffWeights(shared_cost=0.10),
        )

    def test_proposer_tokens_only_change_proposer_role_cost(self):
        short = self.compute(p_tokens=65)
        long = self.compute(p_tokens=260)
        self.assertLess(
            long["linear"]["proposer_role"],
            short["linear"]["proposer_role"],
        )
        self.assertEqual(
            long["linear"]["adversary_role"],
            short["linear"]["adversary_role"],
        )
        self.assertEqual(long["linear"]["shared"], short["linear"]["shared"])

    def test_judge_tokens_only_change_shared_cost(self):
        short = self.compute(pair_prompt=200)
        long = self.compute(pair_prompt=1800)
        self.assertEqual(
            long["linear"]["proposer_role"],
            short["linear"]["proposer_role"],
        )
        self.assertEqual(
            long["linear"]["adversary_role"],
            short["linear"]["adversary_role"],
        )
        self.assertLess(long["linear"]["shared"], short["linear"]["shared"])


class TestSemanticEmbedding(unittest.TestCase):
    def test_encoder_uses_only_final_backbone_layer(self):
        import torch

        class Tokenizer:
            def __call__(self, *args, **kwargs):
                return {
                    "input_ids": torch.tensor([[1, 2, 3]]),
                    "attention_mask": torch.tensor([[1, 1, 1]]),
                }

        class Backbone:
            def __init__(self):
                self.called = False

            def __call__(
                self,
                input_ids,
                attention_mask,
                output_hidden_states,
                use_cache,
                return_dict,
            ):
                self.called = True
                assert output_hidden_states is False
                assert use_cache is False
                return SimpleNamespace(
                    last_hidden_state=torch.ones((1, 3, 4))
                )

        backbone = Backbone()
        model = SimpleNamespace(model=backbone, device=torch.device("cpu"))
        vector = encode_context(model, Tokenizer(), "context", max_length=8)
        self.assertTrue(backbone.called)
        self.assertEqual(vector.shape, (4,))
        self.assertTrue(np.allclose(vector, np.ones(4)))


if __name__ == "__main__":
    unittest.main()
