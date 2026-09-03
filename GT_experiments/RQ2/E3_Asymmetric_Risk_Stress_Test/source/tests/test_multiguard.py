import unittest

from game_theory_experiments_v11_8_multiguard.fit_game import risk_score, target_value


class TestRiskObjective(unittest.TestCase):
    def test_positive_bonus_increases_score(self):
        prediction = {"self": 0.1, "joint": 0.1, "positive": 0.4, "harm": 0.0}
        self.assertGreater(risk_score(prediction, 0.5, 2.0), risk_score(prediction, 0.0, 2.0))

    def test_harm_multiplier_reduces_score(self):
        prediction = {"self": 0.3, "joint": 0.1, "positive": 0.0, "harm": 0.2}
        self.assertLess(risk_score(prediction, 0.0, 3.0), risk_score(prediction, 0.0, 1.0))

    def test_harm_target_is_loss_magnitude(self):
        self.assertEqual(target_value({"self": 0.0, "joint": -0.7}, "harm"), 0.7)
        self.assertEqual(target_value({"self": 0.0, "joint": 0.7}, "harm"), 0.0)

    def test_positive_target_never_includes_loss(self):
        self.assertEqual(target_value({"self": 0.0, "joint": -0.7}, "positive"), 0.0)
        self.assertEqual(target_value({"self": 0.0, "joint": 0.7}, "positive"), 0.7)

    def test_joint_gain_contributes_to_score(self):
        low = {"self": 0.0, "joint": 0.0, "positive": 0.0, "harm": 0.0}
        high = {"self": 0.0, "joint": 0.3, "positive": 0.0, "harm": 0.0}
        self.assertGreater(risk_score(high, 0.0, 2.0), risk_score(low, 0.0, 2.0))


if __name__ == "__main__":
    unittest.main()
