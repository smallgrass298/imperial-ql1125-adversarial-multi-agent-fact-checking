from __future__ import annotations

import copy
import unittest

from game_theory_experiments_v13_bonded_paj.analyze import (
    _force_accept,
    _select_train_candidate,
    empirical_payoff_matrix,
    group_cells,
    matched_a3_summary,
    solve_restricted_sequential_game,
)
from game_theory_experiments_v13_bonded_paj.payoffs import materialise


def dimensions(value):
    return {"D": value, "C": value, "E": value, "K": value, "H": 0}


def row(index, bond, *, p_hash="same", action="CHALLENGE", p_label=0, a_label=1):
    return {
        "index": index,
        "claim_key": f"claim-{index}",
        "bond": bond,
        "p_report_hash": p_hash,
        "confidence": {"normalized_log_scores": [3.0, 1.0, 0.0]},
        "proposer": {
            "parsed_ok": True,
            "label": p_label,
            "evidence": [1],
            "reason": "P report",
        },
        "adversary": {
            "parsed_ok": True,
            "protocol_valid": True,
            "action": action,
            "label": a_label,
            "evidence": [2],
            "reason": "A report",
        },
        "judge": {
            "parsed_ok": True,
            "scores": {"P": dimensions(2), "A": dimensions(4)},
        },
        "true_label": a_label,
        "gold_evidence_sets": [[2]],
    }


def candidate(*, safe, joint, margin):
    checks = {
        "accuracy_safe": safe,
        "macro_f1_safe": True,
        "evidence_f1_safe": True,
        "fever_joint_safe": True,
    }
    return {
        "margin": margin,
        "summary": {
            "hard_safe": all(checks.values()),
            "hard_safety_checks": checks,
            "game": {"mean_joint_utility": joint, "evidence_f1": 0.5},
        },
    }


class TestAnalysisIntegrity(unittest.TestCase):
    def test_complete_two_bond_cells_share_exact_p(self):
        game = group_cells([row(0, "P-HIGH-BOND"), row(0, "P-LOW-BOND")])
        self.assertEqual(set(game["claim-0"]), {"HIGH-BOND", "LOW-BOND"})

        missing = [row(0, "HIGH")]
        with self.assertRaisesRegex(ValueError, "expected"):
            group_cells(missing)

        changed = row(0, "LOW", p_hash="different")
        with self.assertRaisesRegex(ValueError, "share exactly one P"):
            group_cells([row(0, "HIGH"), changed])

    def test_safety_has_priority_over_higher_joint_utility(self):
        unsafe_high = candidate(safe=False, joint=100.0, margin=0.0)
        safe_low = candidate(safe=True, joint=1.0, margin=0.5)
        selected, status = _select_train_candidate([unsafe_high, safe_low])
        self.assertEqual(selected, safe_low)
        self.assertIn("safe_train", status)

    def test_margin_tie_break_is_conservative(self):
        low = candidate(safe=True, joint=1.0, margin=0.25)
        high = candidate(safe=True, joint=1.0, margin=1.0)
        selected, _ = _select_train_candidate([low, high])
        self.assertEqual(selected, high)

    def test_forced_accept_preserves_the_exact_p_output(self):
        value = row(0, "HIGH")
        accepted = _force_accept(value)
        self.assertEqual(accepted["adversary"]["action"], "ACCEPT")
        self.assertEqual(accepted["adversary"]["label"], value["proposer"]["label"])
        self.assertEqual(
            accepted["adversary"]["evidence"], value["proposer"]["evidence"]
        )
        self.assertIsNone(accepted["judge"])
        self.assertEqual(value["adversary"]["action"], "CHALLENGE")
        self.assertEqual(materialise(accepted)["outcome"]["final"]["label_source"], "P")

    def test_restricted_matrix_has_all_four_declared_cells_and_zero_spne_regret(self):
        game = group_cells([row(0, "HIGH"), row(0, "LOW")])
        matrix = empirical_payoff_matrix(game, margin=0.0)
        self.assertEqual(
            set(matrix),
            {
                "HIGH-BOND|A-ACCEPT",
                "HIGH-BOND|A-AUDIT",
                "LOW-BOND|A-ACCEPT",
                "LOW-BOND|A-AUDIT",
            },
        )
        solution = solve_restricted_sequential_game(matrix)
        self.assertAlmostEqual(solution["p_regret"], 0.0)
        self.assertAlmostEqual(solution["a_regret"], 0.0)
        self.assertIn(solution["p_bond"], {"HIGH-BOND", "LOW-BOND"})

    def test_matched_a3_requires_complete_claims_and_exact_shared_p_hash(self):
        game = group_cells([row(0, "HIGH"), row(0, "LOW")])
        a3 = {
            "claim_key": "claim-0",
            "p_report_hash": "same",
            "matched_p_report_hash": "same",
            "true_label": 1,
            "gold_evidence_sets": [[2]],
            "outcome": {"final": {"label": 1, "evidence": [2]}},
        }
        summary, _ = matched_a3_summary([a3], game)
        self.assertTrue(summary["complete_match"])
        stale = copy.deepcopy(a3)
        stale["p_report_hash"] = "stale"
        with self.assertRaisesRegex(ValueError, "exact P"):
            matched_a3_summary([stale], game)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            matched_a3_summary([a3, copy.deepcopy(a3)], game)


if __name__ == "__main__":
    unittest.main()
