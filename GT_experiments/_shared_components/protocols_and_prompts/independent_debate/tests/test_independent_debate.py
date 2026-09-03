from __future__ import annotations

import unittest

from game_theory_experiments_v11_independent_debate.config import A_ACTIONS, P_ACTIONS
from game_theory_experiments_v11_independent_debate.fit_game import action_key, qre
from game_theory_experiments_v11_independent_debate.payoffs import materialise


class TestV11(unittest.TestCase):
    def test_qre_tracks_both_players_dominant_actions(self):
        matrix = {}
        for p in P_ACTIONS:
            for a in A_ACTIONS:
                matrix[action_key(p, a)] = {
                    "p": 2.0 if p == "P-DECOMPOSE" else 0.0,
                    "a": 2.0 if a == "A-BOUNDARY" else 0.0,
                    "joint": 1.0,
                }
        result = qre(matrix)
        self.assertEqual(result["p_action"], "P-DECOMPOSE")
        self.assertEqual(result["a_action"], "A-BOUNDARY")
        self.assertGreater(result["p_probabilities"]["P-DECOMPOSE"], 0.9)
        self.assertGreater(result["a_probabilities"]["A-BOUNDARY"], 0.9)

    def test_materialise_uses_judge_winner_without_gold_input_to_judge(self):
        record = {
            "true_label": 2,
            "gold_evidence_sets": [[1]],
            "scout": {},
            "proposer": {"label": 0, "evidence": [2]},
            "adversary": {"label": 2, "evidence": [1]},
            "rebuttal": None,
            "judge": {
                "label": 2, "evidence": [1], "winner": "A",
                "evidence_action": "KEEP_A", "parsed_ok": True,
                "citations_valid": True, "reason": "Evidence one is decisive.",
            },
        }
        value = materialise(record)
        self.assertEqual(value["outcome"]["final"]["label"], 2)
        self.assertTrue(value["outcome"]["fever_ok"])
        self.assertGreater(value["payoffs"]["adversary_utility"], value["payoffs"]["proposer_utility"])


if __name__ == "__main__":
    unittest.main()
