from __future__ import annotations

import copy
import unittest

from game_theory_experiments_v13_bonded_paj.metrics import (
    compare,
    evaluate,
    task_deltas,
)
from game_theory_experiments_v13_bonded_paj.payoffs import (
    linear_score,
    materialise,
    resolve_outcome,
)


def dimensions(value):
    return {
        "direct_support": value,
        "coverage": value,
        "citation_faithfulness": value,
        "core_correctness": value,
        "unsupported_harm": value,
    }


def record(*, action="CHALLENGE", a_label=1, p_score=2, a_score=4, bond="HIGH-BOND"):
    return {
        "index": 0,
        "bond": bond,
        "proposer": {
            "parsed_ok": True, "label": 0, "evidence": [1], "reason": "p",
            "prompt_tokens": 100, "generated_tokens": 20,
        },
        "adversary": {
            "parsed_ok": True, "protocol_valid": True, "action": action,
            "label": a_label, "evidence": [2], "reason": "a",
            "prompt_tokens": 120, "generated_tokens": 20,
        },
        "judge": {
            "parsed_ok": True,
            "scores": {"P": dimensions(p_score), "A": dimensions(a_score)},
            "prompt_tokens": 160, "generated_tokens": 20,
        },
        "true_label": 1,
        "gold_evidence_sets": [[2]],
    }


class TestGoldFreeDecision(unittest.TestCase):
    def test_published_linear_formula(self):
        self.assertAlmostEqual(
            linear_score({"D": 5, "C": 4, "E": 3, "K": 2, "H": 1}),
            3.5,
        )

    def test_accept_always_falls_back_to_p(self):
        resolved = resolve_outcome(record(action="ACCEPT", a_score=5), margin=0.0)
        self.assertEqual(resolved["winner"], "P")

    def test_invalid_challenge_falls_back_to_p(self):
        value = record(a_score=5)
        value["adversary"]["protocol_valid"] = False
        self.assertEqual(resolve_outcome(value, margin=0.0)["winner"], "P")

    def test_judge_failure_falls_back_to_p(self):
        value = record(a_score=5)
        value["judge"]["parsed_ok"] = False
        self.assertEqual(resolve_outcome(value, margin=0.0)["winner"], "P")

    def test_a_requires_strict_score_margin(self):
        # Constant dimensions produce linear score 0.75 * value.
        value = record(p_score=2, a_score=3)
        self.assertEqual(resolve_outcome(value, margin=0.75)["winner"], "P")
        self.assertEqual(resolve_outcome(value, margin=0.74)["winner"], "A")

    def test_bond_does_not_change_judge_threshold(self):
        high = record(bond="HIGH-BOND", p_score=2, a_score=3)
        low = copy.deepcopy(high)
        low["bond"] = "LOW-BOND"
        self.assertEqual(
            resolve_outcome(high, margin=0.5)["winner"],
            resolve_outcome(low, margin=0.5)["winner"],
        )
        self.assertFalse(resolve_outcome(high, 0.5)["events"]["bond_affects_judge_margin"])

    def test_outcome_resolution_does_not_require_gold(self):
        value = record()
        value.pop("true_label")
        value.pop("gold_evidence_sets")
        self.assertEqual(resolve_outcome(value, margin=0.0)["winner"], "A")


class TestOfflinePayoffs(unittest.TestCase):
    def test_materialise_moves_gold_into_explicit_offline_block(self):
        value = materialise(record(), margin=0.0)
        self.assertEqual(value["phase"], "offline_materialised")
        self.assertEqual(value["offline_gold"]["true_label"], 1)
        self.assertEqual(value["true_label"], 1)
        self.assertTrue(value["outcome"]["events"]["gold_used_only_offline"])

    def test_high_and_low_are_quarter_stakes(self):
        correct = record(action="ACCEPT")
        correct["proposer"]["label"] = 1
        correct["proposer"]["evidence"] = [2]
        high = materialise(correct, margin=0.0)
        low_input = copy.deepcopy(correct)
        low_input["bond"] = "LOW-BOND"
        low = materialise(low_input, margin=0.0)
        self.assertEqual(high["payoffs"]["p_local"], 10.0)
        self.assertEqual(low["payoffs"]["p_local"], 2.5)

        wrong_high = materialise(record(action="ACCEPT"), margin=0.0)
        wrong_low_input = record(action="ACCEPT", bond="LOW-BOND")
        wrong_low = materialise(wrong_low_input, margin=0.0)
        self.assertEqual(wrong_high["payoffs"]["p_local"], -50.0)
        self.assertEqual(wrong_low["payoffs"]["p_local"], -12.5)

    def test_a_is_rewarded_for_realised_correction_scaled_by_bond(self):
        high = materialise(record(bond="HIGH-BOND"), margin=0.0)
        low = materialise(record(bond="LOW-BOND"), margin=0.0)
        self.assertEqual(high["payoffs"]["a_local"], 20.0)
        self.assertEqual(low["payoffs"]["a_local"], 5.0)
        self.assertEqual(high["payoffs"]["features"]["successful_correction"], 1.0)

    def test_private_player_utilities_are_separate_from_system_reward(self):
        output = materialise(record(), margin=0.0)
        payoffs = output["payoffs"]
        self.assertEqual(payoffs["proposer_utility"], payoffs["p_local"])
        self.assertEqual(payoffs["adversary_utility"], payoffs["a_local"])
        self.assertEqual(payoffs["system_utility"], payoffs["shared"])
        self.assertEqual(payoffs["social_welfare"], payoffs["joint_utility"])

    def test_correct_accept_malicious_block_and_harm_are_distinct(self):
        accept = record(action="ACCEPT")
        accept["proposer"]["label"] = 1
        accept["proposer"]["evidence"] = [2]
        accepted = materialise(accept, margin=0.0)
        self.assertEqual(accepted["payoffs"]["a_local"], 5.0)

        blocked = record(a_label=0, p_score=4, a_score=2)
        blocked["proposer"]["label"] = 1
        blocked["proposer"]["evidence"] = [2]
        blocked_value = materialise(blocked, margin=0.0)
        self.assertEqual(blocked_value["outcome"]["final"]["label_source"], "P")
        self.assertEqual(blocked_value["payoffs"]["a_local"], -30.0)
        self.assertEqual(blocked_value["payoffs"]["features"]["malicious_blocked"], 1.0)

        harmful = copy.deepcopy(blocked)
        harmful["judge"]["scores"] = {"P": dimensions(2), "A": dimensions(4)}
        harmful_value = materialise(harmful, margin=0.0)
        self.assertEqual(harmful_value["outcome"]["final"]["label_source"], "A")
        self.assertEqual(harmful_value["payoffs"]["a_local"], -50.0)
        self.assertEqual(harmful_value["payoffs"]["features"]["harmful_override"], 1.0)

    def test_metrics_include_behaviour_utility_and_deltas(self):
        helpful = materialise(record(), margin=0.0)
        p_only = materialise(record(action="ACCEPT"), margin=0.0)
        summary = evaluate([helpful, p_only])
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["source_counts"], {"A": 1, "P": 1})
        self.assertIn("override_precision", summary["behaviour"])
        self.assertIn("mean_joint_utility", summary)

        helpful_summary = evaluate([helpful])
        p_summary = evaluate([p_only])
        self.assertGreater(task_deltas(helpful_summary, p_summary)["accuracy"], 0.0)
        paired = compare([helpful], [p_only])
        self.assertEqual(paired["paired_label_outcomes"]["candidate_only_correct"], 1)


if __name__ == "__main__":
    unittest.main()
