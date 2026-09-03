from __future__ import annotations

import unittest

from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v8_evidence_game.payoffs import materialise
from game_theory_experiments_v8_4_candidate_ranker.features import FEATURE_NAMES, candidate_features
from game_theory_experiments_v8_4_candidate_ranker.fit_ranker import _result_for_edit, _target


def row():
    p = {
        "label": 0, "evidence": [1, 3], "reason": "A happened in 2019",
        "claim_components": "A happened; 2019", "parsed_ok": True,
        "prompt_tokens": 1, "generated_tokens": 1,
    }
    p.update(role_evidence_metrics(p, [{1, 2}], {1, 2, 3, 4}))
    return materialise({
        "index": 0, "claim_key": "k", "statement": "A happened in 2019",
        "numbered_ruling": "[1] A happened.\n[2] It occurred in 2019.\n[3] Other context.\n[4] Unrelated.",
        "true_label": 0, "gold_evidence_sets": [[1, 2]],
        "visible_evidence_indices": [1, 2, 3, 4], "p_action": "P-FALSIFY",
        "a_action": "A-ACCEPT", "proposer": p,
        "adversary": {"strategy": "A-ACCEPT", "protocol_valid": True, "prompt_tokens": 0, "generated_tokens": 0},
        "arbiter": None,
    })


class TestCandidateRanker(unittest.TestCase):
    def test_features_are_complete_and_gold_free(self):
        features = candidate_features(row(), 2)
        self.assertEqual(set(features), set(FEATURE_NAMES))
        self.assertFalse(any("gold" in name for name in features))

    def test_missing_gold_sentence_has_positive_atomic_target(self):
        value = row()
        base = _result_for_edit(value, "ADD", [])
        repaired = _result_for_edit(value, "ADD", [2])
        self.assertGreater(_target(repaired, base), 0.0)


if __name__ == "__main__":
    unittest.main()

