from __future__ import annotations

import unittest

from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v8_evidence_game.payoffs import materialise
from game_theory_experiments_v8_3_causal_audit.audit import (
    direct_result, gold_edit_oracle, invalid_reason, judged_result, proposer_result,
)


def record(accepted=False):
    p = {
        "label": 0, "evidence": [1, 3], "reason": "r", "parsed_ok": True,
        "prompt_tokens": 10, "generated_tokens": 10,
    }
    p.update(role_evidence_metrics(p, [{1, 2}], {1, 2, 3, 4}))
    return materialise({
        "index": 1, "claim_key": "k", "true_label": 0,
        "gold_evidence_sets": [[1, 2]], "visible_evidence_indices": [1, 2, 3, 4],
        "p_action": "P-FALSIFY", "a_action": "A-COMPLETE", "proposer": p,
        "adversary": {
            "strategy": "A-COMPLETE", "audit_decision": "PROPOSE",
            "simple_decision": "ADD", "label": 0, "support_evidence": [2],
            "add_evidence": [2], "remove_evidence": [], "protocol_valid": True,
            "parsed_ok": True, "prompt_tokens": 5, "generated_tokens": 5,
        },
        "arbiter": {
            "accepted": accepted, "parsed_ok": True, "reason": "r",
            "prompt_tokens": 5, "generated_tokens": 5,
        },
    })


class TestCausalAudit(unittest.TestCase):
    def test_gold_oracle_finds_repairable_missing_evidence(self):
        row = record(False)
        oracle = gold_edit_oracle(row, 3, "f1_first")
        self.assertEqual(oracle["action"], "A-COMPLETE")
        # COMPLETE is add-only, so the existing noisy citation 3 remains.
        self.assertEqual(oracle["evidence"], [1, 2, 3])
        self.assertGreater(oracle["evidence_f1"], proposer_result(row)["evidence_f1"])

    def test_direct_vs_verifier_separates_the_bottleneck(self):
        row = record(False)
        self.assertGreater(direct_result(row)["evidence_f1"], proposer_result(row)["evidence_f1"])
        self.assertEqual(judged_result(row)["evidence_f1"], proposer_result(row)["evidence_f1"])

    def test_invalid_prune_reason_is_specific(self):
        row = record(False)
        row["a_action"] = "A-PRUNE"
        row["adversary"].update({
            "strategy": "A-PRUNE", "simple_decision": "REMOVE",
            "support_evidence": [2], "remove_evidence": [2],
            "add_evidence": [], "protocol_valid": False,
        })
        self.assertEqual(invalid_reason(row), "remove_indices_not_cited_by_P")


if __name__ == "__main__":
    unittest.main()
