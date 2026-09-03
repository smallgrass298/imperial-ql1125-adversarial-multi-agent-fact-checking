import unittest

from game_theory_experiments_v8_7_pairwise_game.models import (
    PairwiseRanker, TwoStageActionModel,
)


class TestPairwiseModels(unittest.TestCase):
    def examples(self):
        return [
            {"group": 1, "features": {"x": 0.0, "z": 1.0}, "target": -0.2},
            {"group": 1, "features": {"x": 1.0, "z": 1.0}, "target": 0.4},
            {"group": 2, "features": {"x": 0.2, "z": 1.0}, "target": -0.1},
            {"group": 2, "features": {"x": 0.9, "z": 1.0}, "target": 0.3},
        ]

    def test_pairwise_ranker_learns_within_group_order(self):
        model = PairwiseRanker(("x", "z"), alpha=0.1).fit(self.examples())
        self.assertGreater(
            model.predict({"x": 1.0, "z": 1.0}),
            model.predict({"x": 0.0, "z": 1.0}),
        )

    def test_two_stage_model_round_trip(self):
        model = TwoStageActionModel(("x", "z"), 0.1).fit(
            self.examples(), benefit_steps=100, benefit_l2=0.01,
        )
        restored = TwoStageActionModel.from_dict(model.to_dict())
        value = restored.predict({"x": 0.8, "z": 1.0})
        self.assertIn("benefit_probability", value)
        self.assertIn("pairwise_rank_score", value)
        self.assertGreaterEqual(value["benefit_probability"], 0.0)
        self.assertLessEqual(value["benefit_probability"], 1.0)


if __name__ == "__main__":
    unittest.main()
