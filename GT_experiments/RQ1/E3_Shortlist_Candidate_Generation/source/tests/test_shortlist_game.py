from __future__ import annotations

import unittest
from unittest.mock import patch

from game_theory_experiments_v8_5_shortlist_game.fit_policy import choose
from game_theory_experiments_v8_5_shortlist_game.parsing import generate_adversary, generate_verifier
from game_theory_experiments_v8_5_shortlist_game.prompts import adversary_prompt


class TestV85(unittest.TestCase):
    def setUp(self):
        self.p = {"label": 0, "evidence": [1, 3]}
        self.candidates = [
            {"candidate_id": "C1", "index": 2, "text": "missing", "ranker_score": .2},
            {"candidate_id": "C2", "index": 4, "text": "other", "ranker_score": .1},
        ]

    def _a(self, action, raw):
        with patch("game_theory_experiments_v8_5_shortlist_game.parsing._run", return_value=(raw, 2, 2, .1)):
            return generate_adversary(None, None, "prompt", action, self.p, self.candidates, 20)

    def test_select_maps_candidate_id_not_free_index(self):
        value = self._a("A-COMPLETE", "DECISION: SELECT\nCANDIDATE_ID: C1\nERROR_TYPE: MISSING_LINK\nREASON: needed")
        self.assertTrue(value["protocol_valid"])
        self.assertEqual(value["add_evidence"], [2])

    def test_unknown_candidate_is_invalid(self):
        value = self._a("A-COMPLETE", "DECISION: SELECT\nCANDIDATE_ID: C9\nERROR_TYPE: MISSING_LINK\nREASON: needed")
        self.assertFalse(value["protocol_valid"])
        self.assertEqual(value["add_evidence"], [])

    def test_pass_requires_none(self):
        good = self._a("A-PRUNE", "DECISION: PASS\nCANDIDATE_ID: NONE\nERROR_TYPE: NONE\nREASON: keep")
        bad = self._a("A-PRUNE", "DECISION: PASS\nCANDIDATE_ID: C1\nERROR_TYPE: NONE\nREASON: keep")
        self.assertTrue(good["protocol_valid"])
        self.assertFalse(bad["protocol_valid"])

    def test_verifier_accepts_only_three_consistent_fields(self):
        a = self._a("A-COMPLETE", "DECISION: SELECT\nCANDIDATE_ID: C1\nERROR_TYPE: MISSING_LINK\nREASON: needed")
        raw = "PROPOSAL_SUPPORTED: YES\nPROPOSAL_NECESSARY: YES\nDECISION: ACCEPT\nREASON: valid"
        with patch("game_theory_experiments_v8_5_shortlist_game.parsing._run", return_value=(raw, 2, 2, .1)):
            value = generate_verifier(None, None, "prompt", a, 20)
        self.assertTrue(value["accepted"])

    def test_separate_thresholds_prevent_default_add_bias(self):
        values = {"A-COMPLETE": .04, "A-PRUNE": .05}
        self.assertEqual(choose(values, .05, .01), "A-PRUNE")
        self.assertEqual(choose(values, .05, .06), "A-ACCEPT")

    def test_prompt_contains_no_gold_and_forbids_free_indices(self):
        value = adversary_prompt("A-COMPLETE", "claim", "P", "[1] e", "C1 -> [2] e")
        self.assertNotIn("gold", value.lower())
        self.assertIn("must not invent", value)


if __name__ == "__main__":
    unittest.main()

