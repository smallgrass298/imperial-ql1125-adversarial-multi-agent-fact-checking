import unittest

from game_theory_experiments_v2.metrics import (
    PayoffWeights,
    action_from_labels,
    compute_payoffs,
    game_events,
    structural_action_valid,
)


class TestActionSemantics(unittest.TestCase):
    def test_action_is_derived_from_verdict_relation(self):
        self.assertEqual(action_from_labels(2, 2), "CONFIRM")
        self.assertEqual(action_from_labels(2, 1), "CHALLENGE")
        self.assertEqual(action_from_labels(-1, 1), "UNKNOWN")

    def test_correct_confirmation(self):
        events = game_events(2, 2, 2, 2, "CONFIRM", "NO")
        self.assertTrue(events["correct_confirmation"])
        self.assertFalse(events["challenge"])

    def test_valid_correction(self):
        events = game_events(1, 2, 2, 2, "CHALLENGE", "NO")
        self.assertTrue(events["valid_correction"])
        self.assertFalse(events["baseless_challenge"])

    def test_three_failure_modes_are_distinct(self):
        baseless = game_events(2, 1, 2, 2, "CHALLENGE")
        missed = game_events(1, 1, 1, 2, "CONFIRM")
        ineffective = game_events(0, 1, 0, 2, "CHALLENGE")
        self.assertTrue(baseless["baseless_challenge"])
        self.assertTrue(missed["missed_error"])
        self.assertTrue(ineffective["ineffective_challenge"])
        self.assertFalse(ineffective["baseless_challenge"])

    def test_structural_action_validation(self):
        visible = {0, 1, 2}
        self.assertTrue(
            structural_action_valid(
                {
                    "action": "CHALLENGE",
                    "target_component": "date in the claim",
                    "evidence": [1],
                },
                visible,
            )
        )
        self.assertFalse(
            structural_action_valid(
                {
                    "action": "CHALLENGE",
                    "target_component": "NONE",
                    "evidence": [1],
                },
                visible,
            )
        )


class TestPayoff(unittest.TestCase):
    @staticmethod
    def record(fever_ok):
        role = {
            "label": 2,
            "evidence_precision": 1.0,
            "evidence_recall": 1.0,
            "evidence_f1": 1.0,
            "invalid_citations": {"rate": 0.0},
        }
        return {
            "proposer": dict(role),
            "adversary": dict(role),
            "judge": dict(role),
            "true_label": 2,
            "events": game_events(2, 2, 2, 2, "CONFIRM"),
            "fever_ok": fever_ok,
            "total_tokens": 1000,
        }

    def test_fever_contributes_to_shared_payoff(self):
        with_fever = compute_payoffs(self.record(True))
        without_fever = compute_payoffs(self.record(False))
        difference = (
            with_fever["linear"]["shared"] - without_fever["linear"]["shared"]
        )
        self.assertAlmostEqual(difference, PayoffWeights().shared_fever)

    def test_correct_confirmation_has_full_role_reward(self):
        payoff = compute_payoffs(self.record(True))
        self.assertAlmostEqual(
            payoff["linear"]["adversary_role"],
            PayoffWeights().correct_confirmation,
        )


if __name__ == "__main__":
    unittest.main()
