import unittest

from game_theory_experiments_v8_8_constrained_game.fit_policy import choose


class TestConstrainedChoice(unittest.TestCase):
    def row(self):
        return {
            "index": 0, "claim_key": "x", "true_label": 0,
            "gold_evidence_sets": [[1]], "visible_evidence_indices": [1, 2],
            "proposer": {"label": 0, "evidence": [1, 2]},
        }

    def test_comparable_utility_selects_add_not_raw_remove_prevalence(self):
        predictions = {
            "ADD": [{"index": 1, "expected_constrained_utility": 0.20, "pairwise_rank_score": 0.2}],
            "REMOVE": [{"index": 2, "expected_constrained_utility": 0.08, "pairwise_rank_score": 0.9}],
        }
        selected = choose(self.row(), predictions, 0.01, 0.01)
        self.assertEqual(selected["action"], "ADD")

    def test_threshold_can_keep_accept(self):
        predictions = {
            "ADD": [{"index": 1, "expected_constrained_utility": 0.01, "pairwise_rank_score": 1.0}],
            "REMOVE": [{"index": 2, "expected_constrained_utility": -0.1, "pairwise_rank_score": 1.0}],
        }
        selected = choose(self.row(), predictions, 0.02, 0.02)
        self.assertEqual(selected["action"], "ACCEPT")


if __name__ == "__main__":
    unittest.main()
