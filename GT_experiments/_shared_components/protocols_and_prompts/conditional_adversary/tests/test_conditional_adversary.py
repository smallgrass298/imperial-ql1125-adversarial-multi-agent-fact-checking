import unittest

from game_theory_experiments_v11_6_conditional_adversary.parsing import (
    parse_conditional_adversary,
)
from game_theory_experiments_v11_6_conditional_adversary.payoffs import (
    materialise_v116,
)
from game_theory_experiments_v11_6_conditional_adversary.prompts import (
    conditional_adversary_prompt,
)


def raw_response(response, verdict, error, justified, evidence="1"):
    return f"""RESPONSE: {response}
VERDICT: {verdict}
EVIDENCE_SENTENCES: [{evidence}]
TARGET_COMPONENT: the date component
ERROR_TYPE: {error}
CHANGE_JUSTIFIED: {justified}
CLAIM_COMPONENTS: Alpha; date
REASON: Evidence sentence {evidence} supports this audit."""


def source_row(true_label, p_label):
    return {
        "schema_version": "source",
        "rollout_id": "source:train:0:P-DECOMPOSE:A-FALSIFY",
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
            "role": "Proposer",
            "label": p_label,
            "evidence": [1],
            "reason": "P reason",
            "claim_components": "Alpha; date",
            "parsed_ok": True,
            "citations_valid": True,
            "prompt_tokens": 10,
            "generated_tokens": 10,
        },
        "adversary": {},
        "judge": {},
    }


class TestConditionalAdversary(unittest.TestCase):
    def test_confirm_requires_same_label_and_no_error(self):
        valid = parse_conditional_adversary(
            raw_response("CONFIRM_P", "True", "NONE", "NO"),
            "A-FALSIFY", p_label=0, visible=[1, 2],
        )
        invalid = parse_conditional_adversary(
            raw_response("CONFIRM_P", "False", "NONE", "NO"),
            "A-FALSIFY", p_label=0, visible=[1, 2],
        )
        self.assertTrue(valid["parsed_ok"])
        self.assertFalse(invalid["parsed_ok"])

    def test_correction_requires_different_label_specific_error_and_yes(self):
        valid = parse_conditional_adversary(
            raw_response("CORRECT_P", "False", "DATE_QUANTITY", "YES", "2"),
            "A-BOUNDARY", p_label=0, visible=[1, 2],
        )
        invalid = parse_conditional_adversary(
            raw_response("CORRECT_P", "False", "NONE", "YES", "2"),
            "A-BOUNDARY", p_label=0, visible=[1, 2],
        )
        self.assertTrue(valid["parsed_ok"])
        self.assertFalse(invalid["parsed_ok"])

    def test_out_of_pool_citation_is_rejected(self):
        value = parse_conditional_adversary(
            raw_response("CORRECT_P", "False", "CONTRADICTION", "YES", "9"),
            "A-FALSIFY", p_label=0, visible=[1, 2],
        )
        self.assertFalse(value["parsed_ok"])
        self.assertFalse(value["citations_valid"])

    def test_prompt_contains_observable_p_but_no_gold(self):
        prompt = conditional_adversary_prompt(
            "A-BOUNDARY", "Claim", "1. Evidence", "VERDICT: True\nREASON: P report",
        )
        self.assertIn("Proposer report", prompt)
        self.assertIn("P report", prompt)
        self.assertNotIn("gold", prompt.lower())
        self.assertNotIn("true_label", prompt)

    def test_realised_help_is_rewarded_and_realised_harm_is_penalised(self):
        useful_a = parse_conditional_adversary(
            raw_response("CORRECT_P", "True", "CONTRADICTION", "YES"),
            "A-FALSIFY", p_label=2, visible=[1, 2],
        )
        harmful_a = parse_conditional_adversary(
            raw_response("CORRECT_P", "False", "CONTRADICTION", "YES", "2"),
            "A-FALSIFY", p_label=0, visible=[1, 2],
        )
        useful = materialise_v116(
            source_row(true_label=0, p_label=2), useful_a, winner="A",
        )
        harmful = materialise_v116(
            source_row(true_label=0, p_label=0), harmful_a, winner="A",
        )
        self.assertGreater(useful["payoffs"]["features"]["realised_contribution"], 0.0)
        self.assertLess(harmful["payoffs"]["features"]["realised_contribution"], 0.0)
        self.assertGreater(
            useful["payoffs"]["adversary_utility"],
            harmful["payoffs"]["adversary_utility"],
        )

    def test_confirmation_keeps_p_as_final_source(self):
        adversary = parse_conditional_adversary(
            raw_response("CONFIRM_P", "True", "NONE", "NO"),
            "A-BOUNDARY", p_label=0, visible=[1, 2],
        )
        output = materialise_v116(source_row(0, 0), adversary)
        self.assertEqual(output["outcome"]["final"]["label_source"], "P")
        self.assertTrue(output["outcome"]["events"]["a_confirmed_p"])


if __name__ == "__main__":
    unittest.main()

