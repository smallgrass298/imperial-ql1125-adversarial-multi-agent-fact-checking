import unittest

from game_theory_experiments_v11_6_1_protocol_repair.config import (
    PROTOCOL_INVALID_PENALTY,
)
from game_theory_experiments_v11_6_1_protocol_repair.repair_protocol import (
    diagnose_and_repair,
    rematerialise,
)


def raw(response, verdict, error, justified, evidence="1"):
    response_line = f"RESPONSE: {response}\n" if response is not None else ""
    return f"""{response_line}VERDICT: {verdict}
EVIDENCE_SENTENCES: [{evidence}]
TARGET_COMPONENT: date
ERROR_TYPE: {error}
CHANGE_JUSTIFIED: {justified}
CLAIM_COMPONENTS: Alpha; date
REASON: The cited evidence supports this audit."""


def row(raw_output, p_label=0, true_label=0):
    return {
        "schema_version": "11.6",
        "rollout_id": "v11.6:train:0:P-DECOMPOSE:A-FALSIFY",
        "split": "train",
        "index": 0,
        "claim_key": "alpha",
        "article_id": "doc",
        "statement": "Alpha happened in 2020.",
        "numbered_ruling": "1. Alpha happened in 2020.\n2. Alpha happened in 2021.",
        "visible_evidence_indices": [1, 2],
        "true_label": true_label,
        "gold_evidence_sets": [[1]],
        "p_action": "P-DECOMPOSE",
        "a_action": "A-FALSIFY",
        "scout": {},
        "proposer": {
            "label": p_label, "evidence": [1], "reason": "P reason",
            "claim_components": "Alpha; date", "parsed_ok": True,
            "citations_valid": True, "prompt_tokens": 5, "generated_tokens": 5,
        },
        "adversary": {
            "role": "PConditionedAdversary", "strategy": "A-FALSIFY",
            "raw_output": raw_output, "parsed_ok": False,
            "prompt_tokens": 5, "generated_tokens": 5,
        },
        "defense_packet": None,
        "arbitration_passes": [],
        "judge": {},
    }


class TestProtocolRepair(unittest.TestCase):
    def test_normalises_unambiguous_aliases(self):
        value, audit = diagnose_and_repair(
            row(raw("agree with p", "True", "no error", "false")),
        )
        self.assertTrue(value["parsed_ok"])
        self.assertEqual(value["response"], "CONFIRM_P")
        self.assertEqual(value["error_type"], "NONE")
        self.assertEqual(value["change_justified"], "NO")
        self.assertEqual(audit["status"], "normalised_fields")

    def test_infers_only_a_semantically_unique_missing_response(self):
        value, audit = diagnose_and_repair(
            row(raw(None, "False", "contradiction", "yes"), p_label=0),
        )
        self.assertTrue(value["parsed_ok"])
        self.assertEqual(value["response"], "CORRECT_P")
        self.assertEqual(audit["status"], "inferred_response")

    def test_semantic_contradiction_is_not_force_repaired(self):
        value, audit = diagnose_and_repair(
            row(raw("CORRECT_P", "True", "CONTRADICTION", "YES"), p_label=0),
        )
        self.assertFalse(value["parsed_ok"])
        self.assertTrue(value["protocol_fallback"])
        self.assertIn("correct_same_label", audit["reasons"])

    def test_out_of_pool_citation_uses_safe_fallback(self):
        value, audit = diagnose_and_repair(
            row(raw("CORRECT_P", "False", "CONTRADICTION", "YES", "9")),
        )
        self.assertTrue(value["protocol_fallback"])
        self.assertIn("citation_outside_pool", audit["reasons"])
        self.assertEqual(value["label"], 0)
        self.assertEqual(value["evidence"], [1])

    def test_protocol_repair_does_not_read_gold(self):
        first = row(raw("CONFIRM_P", "True", "NONE", "NO"), true_label=0)
        second = dict(first)
        second["true_label"] = 2
        second["gold_evidence_sets"] = [[2]]
        a, audit_a = diagnose_and_repair(first)
        b, audit_b = diagnose_and_repair(second)
        self.assertEqual(a, b)
        self.assertEqual(audit_a, audit_b)

    def test_safe_fallback_receives_explicit_utility_penalty(self):
        fallback, _ = diagnose_and_repair(
            row(raw("CORRECT_P", "True", "CONTRADICTION", "YES")),
        )
        output = rematerialise(
            row(raw("CORRECT_P", "True", "CONTRADICTION", "YES")), fallback,
        )
        self.assertEqual(
            output["payoffs"]["features"]["protocol_invalid_penalty"],
            PROTOCOL_INVALID_PENALTY,
        )
        self.assertTrue(output["outcome"]["events"]["a_protocol_safe_fallback"])


if __name__ == "__main__":
    unittest.main()

