from __future__ import annotations

import inspect
import unittest
from unittest.mock import patch

from game_theory_experiments_v13_bonded_paj.parsing import (
    generate_adversary,
    generate_judge,
    parse_adversary,
    parse_judge,
    parse_proposer,
)
from game_theory_experiments_v13_bonded_paj.prompts import (
    adversary_prompt,
    build_anonymous_judge_prompt,
    candidate_order,
)


def proposer(label=0, evidence=(1, 2)):
    return {
        "label": label,
        "evidence": list(evidence),
        "reason": "Numbered evidence supports the report.",
        "parsed_ok": True,
        "bond": "P-HIGH-BOND",
        "raw_output": "SHOULD NOT ENTER AN ANONYMOUS PROMPT",
    }


ACCEPT = """AUDIT_DECISION: ACCEPT
AUDITED_VERDICT: True
TARGET_ATOMIC_FACT: NONE
TARGET_IMPORTANCE: NONE
ERROR_TYPE: NONE
DECISIVE_EVIDENCE_SENTENCES: []
EVIDENCE_SENTENCES: [1, 2]
REASON: The original label and evidence remain supported."""

CHALLENGE = """AUDIT_DECISION: CHALLENGE
AUDITED_VERDICT: False
TARGET_ATOMIC_FACT: The reported vote occurred in 2014.
TARGET_IMPORTANCE: CORE
ERROR_TYPE: DATE_QUANTITY
DECISIVE_EVIDENCE_SENTENCES: [3]
EVIDENCE_SENTENCES: [2, 3]
REASON: Sentence 3 places the vote in 2016, changing the label."""

JUDGE = """X_SCORES: D=5, C=4, E=5, K=4, H=0
Y_SCORES: D=2, C=2, E=3, K=2, H=2"""


class TestProposerCompatibility(unittest.TestCase):
    def test_parses_unchanged_strong_p_output(self):
        raw = """VERDICT: Half-True
EVIDENCE_SENTENCES: [1, 2]
REASON: One part is supported and another is not established."""
        parsed = parse_proposer(raw, [1, 2, 3])
        self.assertTrue(parsed["parsed_ok"])
        self.assertEqual(parsed["label"], 1)
        self.assertEqual(parsed["evidence"], [1, 2])


class TestAdversaryProtocol(unittest.TestCase):
    def test_accept_preserves_p_exactly(self):
        parsed = parse_adversary(ACCEPT, proposer(), [1, 2, 3], "P-HIGH-BOND")
        self.assertTrue(parsed["parsed_ok"])
        self.assertEqual(parsed["action"], "ACCEPT")
        self.assertEqual(parsed["evidence"], [1, 2])

    def test_accept_cannot_silently_change_evidence(self):
        raw = ACCEPT.replace("[1, 2]", "[1]", 1)
        self.assertFalse(
            parse_adversary(raw, proposer(), [1, 2, 3], "P-LOW-BOND")["parsed_ok"]
        )

    def test_challenge_requires_different_label_and_atomic_target(self):
        valid = parse_adversary(CHALLENGE, proposer(), [1, 2, 3], "HIGH")
        self.assertTrue(valid["parsed_ok"])
        vague = CHALLENGE.replace(
            "The reported vote occurred in 2014.", "the claim"
        )
        self.assertFalse(
            parse_adversary(vague, proposer(), [1, 2, 3], "HIGH")["parsed_ok"]
        )

    def test_challenge_requires_visible_decisive_evidence(self):
        raw = CHALLENGE.replace("[3]", "[99]")
        parsed = parse_adversary(raw, proposer(), [1, 2, 3], "LOW")
        self.assertFalse(parsed["parsed_ok"])
        self.assertFalse(parsed["citations_valid"])

    def test_extra_or_reordered_fields_fail_strict_parser(self):
        raw = "NOTE: audit\n" + ACCEPT
        self.assertFalse(
            parse_adversary(raw, proposer(), [1, 2, 3], "LOW")["parsed_ok"]
        )

    def test_adversary_cannot_reveal_bond_to_judge_in_reason(self):
        raw = CHALLENGE.replace(
            "Sentence 3 places the vote in 2016, changing the label.",
            "Because the bond is high, sentence 3 changes the label.",
        )
        parsed = parse_adversary(raw, proposer(), [1, 2, 3], "HIGH")
        self.assertFalse(parsed["parsed_ok"])
        self.assertTrue(any("hidden bond" in reason for reason in parsed[
            "protocol_failure_reasons"
        ]))

    def test_a_prompt_sees_bond_but_no_gold(self):
        prompt = adversary_prompt("claim", "[1] evidence", "proposal", "HIGH")
        self.assertIn("P-HIGH-BOND", prompt)
        self.assertNotIn("TRUE_LABEL:", prompt)
        self.assertNotIn("GOLD_EVIDENCE:", prompt)
        self.assertIn("Judge must remain blind", prompt)


class TestSingleAnonymousJudge(unittest.TestCase):
    def test_hash_order_is_stable_and_has_two_sides(self):
        self.assertEqual(candidate_order("article-7"), candidate_order("article-7"))
        self.assertEqual(set(candidate_order("article-7")), {"P", "A"})

    def test_prompt_hides_identity_bond_gold_and_third_candidate(self):
        a = {
            "label": 2,
            "evidence": [2, 3],
            "reason": "Sentence 3 changes the label.",
            "bond_observed": "P-HIGH-BOND",
            "role": "Adversary",
            "strategy": "CHALLENGE",
        }
        prompt, x_side, y_side = build_anonymous_judge_prompt(
            "claim", "[1] evidence", "key", proposer(), a
        )
        self.assertEqual({x_side, y_side}, {"P", "A"})
        self.assertNotIn("P-HIGH-BOND", prompt)
        self.assertNotIn("Proposer", prompt)
        self.assertNotIn("Adversary", prompt)
        self.assertNotIn("GOLD", prompt.upper())
        self.assertNotIn("Candidate Z", prompt)
        self.assertNotIn("PREFERRED_CANDIDATE", prompt)

    def test_scores_map_back_through_anonymous_order(self):
        first = parse_judge(JUDGE, "P", "A")
        swapped = parse_judge(JUDGE, "A", "P")
        self.assertTrue(first["parsed_ok"])
        self.assertGreater(first["p_linear_score"], first["a_linear_score"])
        self.assertLess(swapped["p_linear_score"], swapped["a_linear_score"])

    def test_rejects_out_of_range_or_added_preference(self):
        self.assertFalse(parse_judge(JUDGE.replace("D=5", "D=6", 1), "P", "A")["parsed_ok"])
        self.assertFalse(
            parse_judge(JUDGE + "\nPREFERRED_CANDIDATE: X", "P", "A")["parsed_ok"]
        )


class TestRetryAndInformationBoundary(unittest.TestCase):
    def test_adversary_retries_once_after_format_failure(self):
        outputs = [
            ("not executable", 10, 2, 0.1),
            (ACCEPT, 12, 20, 0.2),
        ]
        with patch(
            "game_theory_experiments_v13_bonded_paj.parsing._generate",
            side_effect=outputs,
        ) as mocked:
            result = generate_adversary(
                object(), object(), "claim", "[1] e\n[2] e", "proposal",
                "LOW", proposer(), [1, 2], 7,
            )
        self.assertTrue(result["parsed_ok"])
        self.assertTrue(result["retry_called"])
        self.assertEqual(mocked.call_count, 2)

    def test_valid_judge_is_exactly_one_generation_call(self):
        a = {
            "label": 2, "evidence": [2, 3],
            "reason": "Sentence 3 changes the label.",
        }
        with patch(
            "game_theory_experiments_v13_bonded_paj.parsing._generate",
            return_value=(JUDGE, 10, 10, 0.1),
        ) as mocked:
            result = generate_judge(
                object(), object(), "claim", "[1] e", "key",
                proposer(), a, 9,
            )
        self.assertTrue(result["parsed_ok"])
        self.assertFalse(result["retry_called"])
        self.assertFalse(result["retry_allowed"])
        self.assertEqual(mocked.call_count, 1)

    def test_invalid_judge_also_has_no_second_generation_call(self):
        a = {
            "label": 2, "evidence": [2, 3],
            "reason": "Sentence 3 changes the label.",
        }
        with patch(
            "game_theory_experiments_v13_bonded_paj.parsing._generate",
            return_value=("bad format", 10, 3, 0.1),
        ) as mocked:
            result = generate_judge(
                object(), object(), "claim", "[1] e", "key",
                proposer(), a, 9,
            )
        self.assertFalse(result["parsed_ok"])
        self.assertFalse(result["retry_called"])
        self.assertEqual(mocked.call_count, 1)

    def test_generation_signatures_have_no_hidden_outcome_inputs(self):
        forbidden = {"gold", "gold_label", "true_label", "gold_evidence", "payoff"}
        for function in (generate_adversary, generate_judge):
            names = set(inspect.signature(function).parameters)
            self.assertTrue(names.isdisjoint(forbidden))


if __name__ == "__main__":
    unittest.main()
