import unittest

from game_theory_experiments_v11_6_3_selective_follower.fit_selective_game import (
    choose_a_action,
    task_checks,
)


class TestSelectiveGame(unittest.TestCase):
    def test_a_candidate_maximises_self_but_joint_guard_can_reject(self):
        candidate, deployed, joint_gain = choose_a_action(
            self_delta=0.4, joint_delta=0.01,
            fixed_a="A-BOUNDARY", margin=0.02,
        )
        self.assertEqual(candidate, "A-FALSIFY")
        self.assertEqual(deployed, "A-BOUNDARY")
        self.assertAlmostEqual(joint_gain, 0.01)

    def test_a_joint_safe_switch_is_deployed(self):
        candidate, deployed, _ = choose_a_action(
            self_delta=0.4, joint_delta=0.05,
            fixed_a="A-BOUNDARY", margin=0.02,
        )
        self.assertEqual(candidate, "A-FALSIFY")
        self.assertEqual(deployed, "A-FALSIFY")

    def test_boundary_switch_reverses_delta_direction(self):
        candidate, deployed, joint_gain = choose_a_action(
            self_delta=-0.4, joint_delta=-0.05,
            fixed_a="A-FALSIFY", margin=0.02,
        )
        self.assertEqual(candidate, "A-BOUNDARY")
        self.assertEqual(deployed, "A-BOUNDARY")
        self.assertAlmostEqual(joint_gain, 0.05)

    def test_task_safety_rejects_large_metric_loss(self):
        fixed = {
            "mean_joint_utility": 1.0, "accuracy": 0.8, "macro_f1": 0.7,
            "evidence_f1": 0.5, "fever_joint": 0.6,
        }
        dynamic = dict(fixed)
        dynamic["mean_joint_utility"] = 1.1
        dynamic["accuracy"] = 0.79
        checks = task_checks(dynamic, fixed)
        self.assertFalse(checks["accuracy_safe"])
        self.assertTrue(checks["joint_utility_beats_fixed"])


if __name__ == "__main__":
    unittest.main()
