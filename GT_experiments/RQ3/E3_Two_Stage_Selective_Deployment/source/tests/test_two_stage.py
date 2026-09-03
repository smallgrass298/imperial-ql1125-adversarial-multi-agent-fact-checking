from __future__ import annotations

import inspect
import unittest

from game_theory_experiments_v15_3_two_stage_selector.two_stage import (
    _balanced_folds,
    candidate_features,
)


class InformationBoundaryTests(unittest.TestCase):
    def test_candidate_features_have_no_gold_or_judge_argument(self):
        parameters = set(inspect.signature(candidate_features).parameters)
        self.assertFalse(parameters & {"gold", "offline_targets", "judge"})

    def test_candidate_features_ignore_gold_and_judge(self):
        row = {
            "statement": "claim", "numbered_ruling": "[0] evidence",
            "p_action": "P-DIRECT", "a_action": "A-LABEL-CHALLENGE",
            "proposer": {"label": 0, "evidence": [0], "reason": "P reason"},
            "adversary": {"label": 1, "evidence": [0], "reason": "A reason", "parsed_ok": True,
                           "protocol_valid": True, "action": "LABEL_CHALLENGE"},
            "judge": {"selected_side": "P", "p_linear_score": 5, "a_linear_score": 1},
            "offline_targets": {"true_label": 0, "gold_evidence_sets": [[0]]},
        }
        left = candidate_features(row)
        row["judge"] = {"selected_side": "A", "p_linear_score": 0, "a_linear_score": 9}
        row["offline_targets"] = {"true_label": 2, "gold_evidence_sets": [[9]]}
        right = candidate_features(row)
        self.assertTrue((left == right).all())

    def test_balanced_claim_folds(self):
        folds = _balanced_folds([f"c{i}" for i in range(230)], 5, 4)
        self.assertEqual(len(folds), 230)
        counts = [list(folds.values()).count(index) for index in range(5)]
        self.assertLessEqual(max(counts) - min(counts), 1)


if __name__ == "__main__":
    unittest.main()

