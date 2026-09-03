from __future__ import annotations

import unittest
from unittest.mock import patch

from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v8_evidence_game.features import BELIEF_FEATURE_NAMES, FEATURE_NAMES, audit_features
from game_theory_experiments_v8_evidence_game.fit_policy import choose_action, posterior_types
from game_theory_experiments_v8_evidence_game.parsing import apply_edit, generate_adversary
from game_theory_experiments_v8_evidence_game.payoffs import materialise
from game_theory_experiments_v8_evidence_game.prompts import adversary_prompt


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.p = {"label": 0, "evidence": [1, 3], "reason": "r", "parsed_ok": True}

    def _parse(self, action, raw):
        with patch("game_theory_experiments_v8_evidence_game.parsing._run", return_value=(raw, 10, 8, 0.1)):
            return generate_adversary(None, None, "prompt", action, self.p, [1, 2, 3], 100)

    def test_complete_can_only_add(self):
        raw = """AUDIT_DECISION: PROPOSE
PROPOSED_VERDICT: True
SUPPORT_EVIDENCE: [2]
ADD_EVIDENCE: [2]
REMOVE_EVIDENCE: []
TARGET: missing link
REASON: evidence 2 is needed"""
        parsed = self._parse("A-COMPLETE", raw)
        self.assertTrue(parsed["protocol_valid"])
        self.assertEqual(parsed["add_evidence"], [2])

    def test_prune_cannot_add(self):
        raw = """AUDIT_DECISION: PROPOSE
PROPOSED_VERDICT: True
SUPPORT_EVIDENCE: [3]
ADD_EVIDENCE: [2]
REMOVE_EVIDENCE: [3]
TARGET: noisy citation
REASON: remove 3"""
        self.assertFalse(self._parse("A-PRUNE", raw)["protocol_valid"])

    def test_pass_must_leave_report_unchanged(self):
        raw = """AUDIT_DECISION: PASS
PROPOSED_VERDICT: True
SUPPORT_EVIDENCE: []
ADD_EVIDENCE: []
REMOVE_EVIDENCE: []
TARGET: NONE
REASON: no safe correction"""
        self.assertTrue(self._parse("A-LABEL", raw)["protocol_valid"])

    def test_edit_application_is_deterministic(self):
        a = {"strategy": "A-PRUNE", "remove_evidence": [3], "label": 0}
        self.assertEqual(apply_edit(self.p, a, {"accepted": True}), (0, [1], "A-PRUNE"))
        self.assertEqual(apply_edit(self.p, a, {"accepted": False}), (0, [1, 3], "P"))


class TestGame(unittest.TestCase):
    def _record(self):
        p = {"label": 0, "evidence": [1, 3], "reason": "r", "parsed_ok": True,
             "prompt_tokens": 10, "generated_tokens": 10}
        p.update(role_evidence_metrics(p, [{1, 2}], {1, 2, 3}))
        return {
            "true_label": 0, "gold_evidence_sets": [[1, 2]], "visible_evidence_indices": [1, 2, 3],
            "p_action": "P-FALSIFY", "a_action": "A-COMPLETE", "proposer": p,
            "adversary": {"strategy": "A-COMPLETE", "audit_decision": "PROPOSE",
                            "label": 0, "add_evidence": [2], "remove_evidence": [],
                            "protocol_valid": True, "prompt_tokens": 10, "generated_tokens": 10},
            "arbiter": {"accepted": True, "reason": "supported", "prompt_tokens": 10, "generated_tokens": 10},
        }

    def test_actual_contribution_records_all_metric_deltas(self):
        row = materialise(self._record())
        self.assertEqual(row["outcome"]["final"]["evidence"], [1, 2, 3])
        self.assertIn("evidence_precision", row["payoffs"]["a_actual_contribution"])
        self.assertIn("evidence_recall", row["payoffs"]["a_actual_contribution"])
        self.assertIn("evidence_f1", row["payoffs"]["a_actual_contribution"])

    def test_router_uses_gain_and_validity(self):
        values = {"A-ACCEPT": 0.0, "A-LABEL": .01, "A-COMPLETE": .12, "A-PRUNE": .10}
        validity = {"A-ACCEPT": 1.0, "A-LABEL": .9, "A-COMPLETE": .9, "A-PRUNE": .5}
        self.assertEqual(choose_action(values, validity, .05, .75), "A-COMPLETE")

    def test_bayesian_type_probabilities_sum_to_one(self):
        self.assertAlmostEqual(sum(posterior_types(.2, .4, .6).values()), 1.0)

    def test_features_are_gold_free_and_complete(self):
        row = {
            "statement": "A did not happen before 2020.",
            "numbered_ruling": "[1] A happened in 2019.\n[2] B happened later.\n[3] A was disputed.",
            "p_view": {"indices": [1, 2, 3], "mean_relevance": .3},
            "a_view": {"indices": [1, 2, 3]},
            "proposer": {"label": 0, "evidence": [1, 2], "parsed_ok": True, "reason": "reason", "claim_components": "A;date", "evidence_links": "A->1"},
        }
        values = audit_features(row, .2, .3, .4)
        self.assertTrue(set(FEATURE_NAMES) <= set(values))
        self.assertFalse(any("gold" in key for key in values))
        self.assertTrue(set(BELIEF_FEATURE_NAMES) <= set(values))

    def test_action_prompts_state_non_overlapping_permissions(self):
        complete = adversary_prompt("A-COMPLETE", "c", "[1] e", "p")
        prune = adversary_prompt("A-PRUNE", "c", "[1] e", "p")
        self.assertIn("Never remove evidence", complete)
        self.assertIn("add nothing", prune)


if __name__ == "__main__":
    unittest.main()

