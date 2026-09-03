import unittest
from unittest.mock import patch

from game_theory_experiments_v11_6_2_derived_response.parsing import (
    generate_with_retry,
    parse_derived_adversary,
)
from game_theory_experiments_v11_6_2_derived_response.prompts import adversary_prompt
from game_theory_experiments_v11_6_2_derived_response.finalise_router import readiness


VALID_CONFIRM = """AUDITED_VERDICT: True
EVIDENCE_SENTENCES: [1, 2]
LABEL_CHANGING_ERROR_TYPE: NONE
REASON: The cited evidence supports the claim."""

VALID_CORRECTION = """AUDITED_VERDICT: False
EVIDENCE_SENTENCES: [2]
LABEL_CHANGING_ERROR_TYPE: CONTRADICTION
REASON: Sentence 2 directly contradicts the claim."""


class TestDerivedResponse(unittest.TestCase):
    def test_same_label_derives_confirmation(self):
        parsed = parse_derived_adversary(
            VALID_CONFIRM, "A-FALSIFY", p_label=0, visible={1, 2},
        )
        self.assertTrue(parsed["parsed_ok"])
        self.assertEqual(parsed["response"], "CONFIRM_P")
        self.assertEqual(parsed["change_justified"], "NO")

    def test_different_label_derives_correction(self):
        parsed = parse_derived_adversary(
            VALID_CORRECTION, "A-FALSIFY", p_label=0, visible={1, 2},
        )
        self.assertTrue(parsed["parsed_ok"])
        self.assertEqual(parsed["response"], "CORRECT_P")
        self.assertEqual(parsed["change_justified"], "YES")

    def test_same_label_stray_error_cannot_force_correction(self):
        raw = VALID_CONFIRM.replace("NONE", "BOUNDARY")
        parsed = parse_derived_adversary(
            raw, "A-BOUNDARY", p_label=0, visible={1, 2},
        )
        self.assertTrue(parsed["parsed_ok"])
        self.assertEqual(parsed["response"], "CONFIRM_P")
        self.assertEqual(parsed["error_type"], "NONE")
        self.assertIn("same_label_error_ignored", parsed["protocol_warnings"])

    def test_different_label_requires_specific_error(self):
        raw = VALID_CORRECTION.replace("CONTRADICTION", "NONE")
        parsed = parse_derived_adversary(
            raw, "A-FALSIFY", p_label=0, visible={1, 2},
        )
        self.assertFalse(parsed["parsed_ok"])
        self.assertIn(
            "different_label_requires_specific_error",
            parsed["protocol_failure_reasons"],
        )

    def test_evidence_must_stay_in_visible_pool(self):
        parsed = parse_derived_adversary(
            VALID_CONFIRM, "A-FALSIFY", p_label=0, visible={1},
        )
        self.assertFalse(parsed["parsed_ok"])
        self.assertIn("citation_outside_pool", parsed["protocol_failure_reasons"])

    def test_retry_then_safe_fallback(self):
        outputs = [
            ("bad", 3, 4, 0.1),
            ("still bad", 5, 6, 0.2),
        ]
        with patch(
            "game_theory_experiments_v11_6_2_derived_response.parsing._run",
            side_effect=outputs,
        ):
            value = generate_with_retry(
                object(), object(), "prompt", "A-FALSIFY",
                {"label": 0, "evidence": [1]}, {1, 2}, 100, 100,
            )
        self.assertTrue(value["retry_called"])
        self.assertTrue(value["protocol_fallback"])
        self.assertEqual(value["response"], "PROTOCOL_FALLBACK")
        self.assertEqual(value["label"], 0)
        self.assertEqual(value["prompt_tokens"], 8)
        self.assertEqual(value["generated_tokens"], 10)

    def test_prompt_has_no_redundant_decision_output_field(self):
        prompt = adversary_prompt("A-FALSIFY", "claim", "[1] evidence", "P")
        output_schema = prompt.split("Respond exactly as:", 1)[1]
        self.assertNotIn("RESPONSE:", output_schema)
        self.assertNotIn("CHANGE_JUSTIFIED:", output_schema)
        self.assertIn("AUDITED_VERDICT:", output_schema)

    def test_zero_effective_corrections_cannot_be_test_ready(self):
        gate = {
            "train_oof": {"correction_gate_effective_and_safe": False},
            "validation": {"correction_gate_effective_and_safe": False},
        }
        manifests = {
            "train": {"cells": 100, "protocol_safe_fallback_cells": 0},
            "validation": {"cells": 20, "protocol_safe_fallback_cells": 0},
        }
        ready, audit = readiness(True, gate, manifests)
        self.assertFalse(ready)
        self.assertFalse(audit["effective_correction_gate_train_and_validation"])


if __name__ == "__main__":
    unittest.main()
