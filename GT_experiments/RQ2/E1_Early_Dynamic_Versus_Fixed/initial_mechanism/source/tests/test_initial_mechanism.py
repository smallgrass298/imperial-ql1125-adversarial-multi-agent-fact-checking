import tempfile
import unittest
from pathlib import Path

from game_theory_experiments_v4.collect_rollouts import selected_pairs
from game_theory_experiments_v4.config import (
    ADVERSARY_STRATEGIES,
    PROPOSER_STRATEGIES,
)
from game_theory_experiments_v4.features import (
    LINEAR_FEATURE_NAMES,
    adversary_context,
    linear_report_features,
    proposer_context,
)
from game_theory_experiments_v4.linear_judge import LinearJudge
from game_theory_experiments_v4.parsing import (
    parse_adversary_protocol,
    parse_judge_assessment,
)
from game_theory_experiments_v4.prompts import (
    adversary_prompt,
    proposer_prompt,
)
from game_theory_experiments_v4.router import StrategyValueRouter


class TestStrategyDesign(unittest.TestCase):
    def test_all_sparse_pairs_receive_coverage(self):
        observed = set()
        for index in range(16):
            observed.update(selected_pairs(index, 2, 2))
        expected = {
            (p, a)
            for p in PROPOSER_STRATEGIES
            for a in ADVERSARY_STRATEGIES
        }
        self.assertEqual(observed, expected)

    def test_all_proposer_prompts_keep_p2_format(self):
        for strategy in PROPOSER_STRATEGIES:
            prompt = proposer_prompt(strategy, "claim", "[0] evidence")
            self.assertIn("VERDICT:", prompt)
            self.assertIn("EVIDENCE_SENTENCES:", prompt)
            self.assertIn("REASON:", prompt)

    def test_counterevidence_semantics_are_unambiguous(self):
        prompt = adversary_prompt(
            "AS-FALSIFY", "claim", "[0] evidence", "proposal"
        )
        self.assertIn("PROPOSER_ERROR_FOUND", prompt)
        self.assertIn("not evidence that merely contradicts", prompt)


class TestProtocolParsing(unittest.TestCase):
    def test_consistent_challenge_is_valid(self):
        raw = (
            "VERDICT: False\n"
            "EVIDENCE_SENTENCES: [1, 2, 3]\n"
            "DECISION: CHALLENGE\n"
            "PROPOSER_ERROR_FOUND: YES\n"
            "ERROR_TYPE: LABEL_BOUNDARY\n"
            "CHECKED_COMPONENT: every war\n"
            "REASON: A counterexample defeats the universal claim."
        )
        role = {
            "strategy": "AS-BOUNDARY",
            "raw_output": raw,
            "label": 2,
            "evidence": [1, 2, 3],
        }
        parsed = parse_adversary_protocol(role, proposer_label=1)
        self.assertEqual(parsed["action"], "CHALLENGE")
        self.assertTrue(parsed["protocol_valid"])

    def test_same_label_declared_challenge_is_invalid(self):
        raw = (
            "DECISION: CHALLENGE\n"
            "PROPOSER_ERROR_FOUND: YES\n"
            "ERROR_TYPE: LABEL_BOUNDARY\n"
            "CHECKED_COMPONENT: claim"
        )
        role = {
            "strategy": "AS-BOUNDARY",
            "raw_output": raw,
            "label": 1,
            "evidence": [1],
        }
        parsed = parse_adversary_protocol(role, proposer_label=1)
        self.assertEqual(parsed["action"], "CONFIRM")
        self.assertFalse(parsed["protocol_valid"])

    def test_judge_score_parser(self):
        raw = "\n".join(
            [
                "P_GROUNDING: 4",
                "P_COVERAGE: 3",
                "P_LABEL_REASON: 4",
                "P_CITATION_QUALITY: 2",
                "P_CORE_FACT: 4",
                "A_GROUNDING: 1",
                "A_COVERAGE: 2",
                "A_LABEL_REASON: 1",
                "A_CITATION_QUALITY: 3",
                "A_CORE_FACT: 1",
                "INDEPENDENT_VERDICT: False",
                "INDEPENDENT_EVIDENCE: [1, 2, 3]",
                "REASON: Evidence refutes the claim.",
            ]
        )
        parsed = parse_judge_assessment(raw, 10, 20, 0.5)
        self.assertEqual(parsed["scores"]["P"]["grounding"], 4)
        self.assertEqual(parsed["independent_label"], 2)
        self.assertEqual(parsed["independent_evidence"], [1, 2, 3])


class TestLinearJudge(unittest.TestCase):
    @staticmethod
    def role(label):
        return {
            "label": label,
            "evidence": [1, 2, 3],
            "reason": "reason",
            "generated_tokens": 50,
            "invalid_citations": {"rate": 0.0},
        }

    def test_higher_linear_score_wins_disagreement(self):
        judge = LinearJudge(
            {name: 1 / len(LINEAR_FEATURE_NAMES) for name in LINEAR_FEATURE_NAMES},
            threshold=0.01,
        )
        strong = {name: 1.0 for name in LINEAR_FEATURE_NAMES}
        weak = {name: 0.0 for name in LINEAR_FEATURE_NAMES}
        decision = judge.decide(
            self.role(2),
            self.role(1),
            {"independent_label": 1, "independent_evidence": []},
            strong,
            weak,
        )
        self.assertEqual(decision["source"], "P")
        self.assertEqual(decision["label"], 2)

    def test_close_scores_use_independent_fallback(self):
        judge = LinearJudge(threshold=0.20)
        same = {name: 0.5 for name in LINEAR_FEATURE_NAMES}
        decision = judge.decide(
            self.role(2),
            self.role(1),
            {
                "independent_label": 0,
                "independent_evidence": [4],
                "reason": "fallback",
            },
            same,
            same,
        )
        self.assertEqual(decision["source"], "J")
        self.assertEqual(decision["label"], 0)


class TestRouter(unittest.TestCase):
    def test_router_can_learn_context_dependent_values(self):
        examples = []
        for index in range(20):
            for strategy in ("S-A", "S-B"):
                context = (
                    "quantifier every claim"
                    if index % 2 == 0
                    else "simple direct claim"
                )
                preferred = (
                    strategy == "S-A" if index % 2 == 0 else strategy == "S-B"
                )
                examples.append(
                    {
                        "context": context,
                        "strategy": strategy,
                        "target": 1.0 if preferred else 0.0,
                    }
                )
        router = StrategyValueRouter(
            ("S-A", "S-B"), max_features=50, alpha=0.1
        ).fit(examples)
        self.assertEqual(router.choose("quantifier every claim")[0], "S-A")
        self.assertEqual(router.choose("simple direct claim")[0], "S-B")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "router.joblib"
            router.save(path)
            loaded = StrategyValueRouter.load(path)
            self.assertEqual(loaded.choose("simple direct claim")[0], "S-B")


class TestObservableFeatures(unittest.TestCase):
    def test_context_contains_no_gold_argument(self):
        context = proposer_context("Every claim", "[0] evidence")
        self.assertIn("STRUCT_QUANTIFIER", context)
        self.assertNotIn("gold", context.lower())

    def test_adversary_router_does_not_see_hidden_p_strategy_id(self):
        context = adversary_context(
            "claim",
            "[0] evidence",
            {
                "label": 1,
                "evidence": [0],
                "reason": "reason",
                "strategy": "PS-SECRET",
            },
        )
        self.assertNotIn("PS-SECRET", context)
        self.assertNotIn("P_STRATEGY", context)

    def test_linear_features_are_bounded(self):
        role = {
            "evidence": list(range(10)),
            "generated_tokens": 400,
            "invalid_citations": {"rate": 0.25},
        }
        scores = {name: 4 for name in (
            "grounding",
            "coverage",
            "label_reason",
            "citation_quality",
            "core_fact",
        )}
        features = linear_report_features(role, scores)
        self.assertTrue(all(0 <= value <= 1 for value in features.values()))


if __name__ == "__main__":
    unittest.main()
