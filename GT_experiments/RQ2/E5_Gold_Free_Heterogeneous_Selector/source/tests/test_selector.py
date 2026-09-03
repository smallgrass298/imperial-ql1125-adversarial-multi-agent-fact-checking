from __future__ import annotations

import inspect
import unittest

from game_theory_experiments_v15_1_hetero_selector.selector import (
    _balanced_folds,
    observable_features,
)


class SelectorTests(unittest.TestCase):
    def test_claim_rows_never_cross_folds(self):
        mapping = _balanced_folds([f"c{i}" for i in range(40)], 5, 7)
        self.assertEqual(len(mapping), 40)
        self.assertEqual(sorted(list(mapping.values())).count(0), 8)
        self.assertEqual(mapping, _balanced_folds([f"c{i}" for i in reversed(range(40))], 5, 7))

    def test_observable_feature_signature_has_no_gold_argument(self):
        parameters = set(inspect.signature(observable_features).parameters)
        self.assertFalse(parameters & {"gold", "true_label", "gold_evidence", "offline_targets"})

    def test_observable_features_ignore_offline_gold(self):
        row = {
            "statement": "A claim.",
            "numbered_ruling": "[0] evidence",
            "p_action": "P-DIRECT",
            "a_action": "A-LABEL-CHALLENGE",
            "proposer": {"label": 0, "evidence": [0], "reason": "reason"},
            "adversary": {
                "label": 1, "evidence": [0], "reason": "challenge", "parsed_ok": True,
                "protocol_valid": True, "action": "LABEL_CHALLENGE",
            },
            "judge": {
                "parsed_ok": True, "selected_side": "A", "p_linear_score": 2, "a_linear_score": 3,
            },
            "offline_targets": {"true_label": 0, "gold_evidence_sets": [[0]]},
        }
        left = observable_features(row, "QWEN_A")
        row["offline_targets"] = {"true_label": 2, "gold_evidence_sets": [[9]]}
        right = observable_features(row, "QWEN_A")
        self.assertTrue((left == right).all())


if __name__ == "__main__":
    unittest.main()

