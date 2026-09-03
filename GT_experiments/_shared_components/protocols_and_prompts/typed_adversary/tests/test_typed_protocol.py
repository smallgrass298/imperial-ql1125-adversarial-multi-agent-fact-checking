import unittest
from unittest.mock import patch

from game_theory_experiments_v11_7_typed_adversary.parsing import (
    generate_with_retry,
    parse_typed_adversary,
)
from game_theory_experiments_v11_7_typed_adversary.prompts import adversary_prompt


def report(label="True", error="NONE", target="NONE", ledger="NOT_APPLICABLE"):
    return "\n".join([
        f"AUDITED_VERDICT: {label}",
        "EVIDENCE_SENTENCES: [1]",
        f"LABEL_CHANGING_ERROR_TYPE: {error}",
        f"AUDIT_TARGET: {target}",
        f"COMPONENT_LEDGER: {ledger}",
        "REASON: Sentence 1 decides the audited verdict.",
    ])


class TestTypedProtocol(unittest.TestCase):
    def test_falsify_can_confirm(self):
        value = parse_typed_adversary(report(), "A-FALSIFY", 0, [1])
        self.assertTrue(value["parsed_ok"])
        self.assertEqual(value["response"], "CONFIRM_P")

    def test_falsify_can_make_direct_correction(self):
        value = parse_typed_adversary(
            report("False", "CONTRADICTION", "atomic fact"),
            "A-FALSIFY", 0, [1],
        )
        self.assertTrue(value["parsed_ok"])
        self.assertEqual(value["response"], "CORRECT_P")

    def test_falsify_rejects_boundary_correction(self):
        value = parse_typed_adversary(
            report("Half-True", "BOUNDARY", "scope"), "A-FALSIFY", 0, [1],
        )
        self.assertFalse(value["parsed_ok"])
        self.assertIn("label_change_uses_wrong_strategy_error_type", value["protocol_failure_reasons"])

    def test_falsify_rejects_component_ledger(self):
        value = parse_typed_adversary(
            report(ledger="part = SUPPORTED"), "A-FALSIFY", 0, [1],
        )
        self.assertFalse(value["parsed_ok"])

    def test_boundary_can_make_missing_component_correction(self):
        value = parse_typed_adversary(
            report("Half-True", "MISSING_COMPONENT", "second component",
                   "first = SUPPORTED; second = NOT_ESTABLISHED"),
            "A-BOUNDARY", 0, [1],
        )
        self.assertTrue(value["parsed_ok"])
        self.assertEqual(value["response"], "CORRECT_P")

    def test_boundary_rejects_direct_fact_correction(self):
        value = parse_typed_adversary(
            report("False", "DATE_QUANTITY", "date", "date = CONTRADICTED"),
            "A-BOUNDARY", 0, [1],
        )
        self.assertFalse(value["parsed_ok"])

    def test_citation_must_be_visible(self):
        value = parse_typed_adversary(report(), "A-FALSIFY", 0, [2])
        self.assertFalse(value["parsed_ok"])
        self.assertIn("citation_outside_pool", value["protocol_failure_reasons"])

    def test_prompts_define_exclusive_roles(self):
        p = "VERDICT: True\nEVIDENCE_SENTENCES: [1]\nREASON: x"
        factual = adversary_prompt("A-FALSIFY", "claim", "1. evidence", p)
        boundary = adversary_prompt("A-BOUNDARY", "claim", "1. evidence", p)
        self.assertIn("Do not change the label merely", factual)
        self.assertIn("Do not change the label solely", boundary)
        self.assertIn("COMPONENT_LEDGER must be NOT_APPLICABLE", factual)
        self.assertIn("component-status ledger", boundary)

    def test_two_invalid_generations_fall_back_to_p(self):
        with patch(
            "game_theory_experiments_v11_7_typed_adversary.parsing._run",
            side_effect=[("bad", 2, 3, 0.1), ("still bad", 4, 5, 0.2)],
        ):
            value = generate_with_retry(
                object(), object(), "prompt", "A-FALSIFY",
                {"label": 1, "evidence": [2]}, [1, 2], 100, 100,
            )
        self.assertTrue(value["protocol_fallback"])
        self.assertEqual(value["label"], 1)
        self.assertEqual(value["evidence"], [2])
        self.assertEqual(value["attempts"], 2)


if __name__ == "__main__":
    unittest.main()
