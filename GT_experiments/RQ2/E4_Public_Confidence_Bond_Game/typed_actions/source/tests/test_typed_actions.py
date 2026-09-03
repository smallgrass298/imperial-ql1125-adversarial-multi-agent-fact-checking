from __future__ import annotations

import inspect
import unittest

from game_theory_experiments_v13_4_dual_action_paj.adversary import (
    FIELDS,
    generate_candidate,
    parse_candidate,
)
from game_theory_experiments_v13_4_dual_action_paj.analyze import deploy, gate_trace
from game_theory_experiments_v13_4_dual_action_paj.prompts import candidate_prompt
from game_theory_experiments_v13_4_dual_action_paj.analyze import config_grid
from game_theory_experiments_v13_4_dual_action_paj.dual_adversary import (
    evidence_audit_prompt,
    label_audit_prompt,
    generate_scoped_candidate,
)


VALID = """TRUE_SUPPORT: 18
HALF_TRUE_SUPPORT: 27
FALSE_SUPPORT: 82
AUDITED_VERDICT: False
TARGET_ATOMIC_FACT: The claim states the amount increased.
COUNTEREVIDENCE_SENTENCES: [2]
EVIDENCE_SENTENCES: [1, 2]
REASON: Sentence 2 directly reports a decrease, contradicting the claimed increase."""


def row(bond="P-LOW-BOND"):
    return {
        "claim_key": "c1",
        "bond": bond,
        "proposer": {
            "label": 0, "evidence": [1], "reason": "Sentence 1 supports the increase.",
            "parsed_ok": True, "prompt_tokens": 10, "generated_tokens": 5,
        },
        "adversary_candidate": {
            "label": 2, "evidence": [1, 2], "reason": "Sentence 2 contradicts it.",
            "target_atomic_fact": "The claim states the amount increased.",
            "counterevidence": [2], "decisive_evidence": [2],
            "candidate_support": 80.0, "p_label_support": 55.0, "support_gap": 25.0,
            "parsed_ok": True, "protocol_valid": True,
            "prompt_tokens": 20, "generated_tokens": 8,
        },
        "counterfactual_judge": {
            "parsed_ok": True,
            "scores": {
                "P": {"D": 2, "C": 2, "E": 2, "K": 2, "H": 2},
                "A": {"D": 5, "C": 5, "E": 5, "K": 5, "H": 0},
            },
            "prompt_tokens": 30, "generated_tokens": 5,
        },
        "true_label": 2,
        "gold_evidence_sets": [[2]],
    }


CFG = {
    "low_support_gap": 20.0,
    "high_support_gap": 30.0,
    "minimum_candidate_support": 60.0,
    "judge_margin": 0.2,
    "minimum_judge_core": 3.0,
    "maximum_judge_harm": 2.0,
    "maximum_a_evidence": 10.0,
}


class CandidateProtocolTests(unittest.TestCase):
    def test_dual_prompts_have_disjoint_scopes(self):
        label = label_audit_prompt("claim", "[1] evidence", "P report", "P-LOW-BOND")
        evidence = evidence_audit_prompt("claim", "[1] evidence", "P report", "P-LOW-BOND")
        self.assertIn("LABEL auditor", label)
        self.assertIn("EVIDENCE auditor", evidence)
        self.assertIn("final label MUST remain exactly", evidence)
        self.assertIn("whole three-way label is wrong", label)

    def test_generation_signature_has_no_gold_for_both_candidates(self):
        parameters = inspect.signature(generate_scoped_candidate).parameters
        self.assertNotIn("gold", parameters)
        self.assertNotIn("true_label", parameters)
    def test_fields_contain_no_self_reported_action(self):
        self.assertNotIn("AUDIT_DECISION", FIELDS)
        prompt = candidate_prompt("claim", "[1] evidence", "P report", "P-LOW-BOND")
        requested = prompt.split("Return exactly", 1)[1]
        self.assertNotIn("AUDIT_DECISION:", requested)

    def test_valid_different_label_candidate(self):
        result = parse_candidate(VALID, {"label": 0}, [1, 2], "P-LOW-BOND")
        self.assertTrue(result["parsed_ok"], result["protocol_failure_reasons"])
        self.assertEqual(result["label"], 2)
        self.assertEqual(result["support_gap"], 64.0)

    def test_score_verdict_disagreement_is_rejected(self):
        raw = VALID.replace("AUDITED_VERDICT: False", "AUDITED_VERDICT: True")
        result = parse_candidate(raw, {"label": 0}, [1, 2], "P-LOW-BOND")
        self.assertFalse(result["parsed_ok"])
        self.assertIn("audited verdict is not the unique highest support score", result["protocol_failure_reasons"])

    def test_same_label_has_no_attack(self):
        raw = """TRUE_SUPPORT: 90
HALF_TRUE_SUPPORT: 30
FALSE_SUPPORT: 5
AUDITED_VERDICT: True
TARGET_ATOMIC_FACT: NONE
COUNTEREVIDENCE_SENTENCES: []
EVIDENCE_SENTENCES: [1]
REASON: Sentence 1 directly supports the original label and central fact."""
        result = parse_candidate(raw, {"label": 0}, [1], "P-HIGH-BOND")
        self.assertTrue(result["parsed_ok"], result["protocol_failure_reasons"])

    def test_same_label_may_explain_audited_component(self):
        raw = VALID.replace("FALSE_SUPPORT: 82", "FALSE_SUPPORT: 18")
        raw = raw.replace("TRUE_SUPPORT: 18", "TRUE_SUPPORT: 82")
        raw = raw.replace("AUDITED_VERDICT: False", "AUDITED_VERDICT: True")
        result = parse_candidate(raw, {"label": 0}, [1, 2], "P-LOW-BOND")
        self.assertTrue(result["parsed_ok"], result["protocol_failure_reasons"])
        self.assertEqual(result["label"], 0)

    def test_generation_signature_has_no_gold(self):
        parameters = inspect.signature(generate_candidate).parameters
        self.assertNotIn("gold", parameters)
        self.assertNotIn("true_label", parameters)

    def test_config_grid_has_preregistered_strict_judge_safety(self):
        configs = config_grid()
        self.assertTrue(configs)
        self.assertEqual({c["minimum_judge_core"] for c in configs}, {3.0})
        self.assertEqual({c["maximum_judge_harm"] for c in configs}, {2.0})
        self.assertGreaterEqual(min(c["judge_margin"] for c in configs), 0.5)


class ScoreGateTests(unittest.TestCase):
    def test_evidence_audit_can_win_without_changing_label(self):
        dual = row("P-LOW-BOND")
        label = dual["adversary_candidate"]
        dual["label_candidate"] = label
        dual["label_candidate"]["action_scope"] = "LABEL"
        dual["label_judge"] = {
            "parsed_ok": True,
            "scores": {
                "P": {"D": 4, "C": 4, "E": 4, "K": 4, "H": 0},
                "A": {"D": 2, "C": 2, "E": 2, "K": 2, "H": 3},
            },
        }
        dual["evidence_candidate"] = {
            "label": 0, "evidence": [2], "reason": "Sentence 2 is the tighter support.",
            "target_atomic_fact": "NONE", "counterevidence": [], "decisive_evidence": [],
            "candidate_support": 90.0, "p_label_support": 90.0, "support_gap": 0.0,
            "action_scope": "EVIDENCE", "parsed_ok": True, "protocol_valid": True,
            "prompt_tokens": 20, "generated_tokens": 8,
        }
        dual["evidence_judge"] = {
            "parsed_ok": True,
            "scores": {
                "P": {"D": 2, "C": 2, "E": 2, "K": 2, "H": 2},
                "A": {"D": 5, "C": 5, "E": 5, "K": 5, "H": 0},
            },
            "prompt_tokens": 30, "generated_tokens": 5,
        }
        result = deploy(dual, CFG)
        self.assertEqual(result["adversary"]["audit_scope"], "EVIDENCE")
        self.assertEqual(result["outcome"]["final"]["label"], 0)
        self.assertEqual(result["outcome"]["final"]["evidence"], [2])

    def test_high_bond_requires_more_evidence_gap(self):
        self.assertTrue(gate_trace(row("P-LOW-BOND"), CFG)["eligible_for_judge"])
        self.assertFalse(gate_trace(row("P-HIGH-BOND"), CFG)["eligible_for_judge"])

    def test_deploy_is_challenge_for_low_and_accept_for_high(self):
        low = deploy(row("P-LOW-BOND"), CFG)
        high = deploy(row("P-HIGH-BOND"), CFG)
        self.assertEqual(low["adversary"]["action"], "CHALLENGE")
        self.assertEqual(low["outcome"]["final"]["label_source"], "A")
        self.assertEqual(high["adversary"]["action"], "ACCEPT")
        self.assertEqual(high["outcome"]["final"]["label_source"], "P")

    def test_judge_core_and_evidence_gates_can_block_a(self):
        blocked = row("P-LOW-BOND")
        blocked["counterfactual_judge"]["scores"]["A"]["K"] = 2
        self.assertFalse(gate_trace(blocked, CFG)["eligible_for_judge"])
        blocked = row("P-LOW-BOND")
        blocked["adversary_candidate"]["evidence"] = list(range(12))
        self.assertFalse(gate_trace(blocked, CFG)["eligible_for_judge"])

    def test_public_gate_does_not_use_gold(self):
        first = row()
        second = row()
        second["true_label"] = 0
        second["gold_evidence_sets"] = [[1]]
        self.assertEqual(gate_trace(first, CFG), gate_trace(second, CFG))


if __name__ == "__main__":
    unittest.main()
