from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from game_theory_experiments_v8_5_1_post_selector.features import FEATURE_NAMES, post_features
from game_theory_experiments_v8_5_1_post_selector.fit_selector import choose, test_claim_keys as read_test_keys


class TestSelector(unittest.TestCase):
    def test_separate_thresholds_select_prune(self):
        values = {"A-COMPLETE": .04, "A-PRUNE": .07}
        self.assertEqual(choose(values, .05, .02), "A-PRUNE")
        self.assertEqual(choose(values, .05, .08), "A-ACCEPT")

    def test_test_key_reader_uses_statement_column(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.tsv"
            path.write_text("statement\tannotated_label\nA claim\ttrue\n", encoding="utf-8")
            self.assertEqual(len(read_test_keys(path)), 1)

    def test_post_features_are_gold_free(self):
        row = {
            "statement": "A happened in 2019", "numbered_ruling": "[1] A happened.\n[2] In 2019.",
            "p_view": {"indices": [1, 2], "mean_relevance": .2},
            "a_view": {"indices": [1, 2]},
            "proposer": {"label": 0, "evidence": [1], "reason": "A happened", "parsed_ok": True},
            "a_action": "A-COMPLETE",
            "candidate_shortlists": {
                "A-COMPLETE": [{"candidate_id": "C1", "index": 2, "ranker_score": .2}],
                "A-PRUNE": [{"candidate_id": "C1", "index": 1, "ranker_score": .1}],
            },
            "adversary": {
                "audit_decision": "PROPOSE", "protocol_valid": True,
                "selected_index": 2, "reason": "The date is missing.",
            },
            "arbiter": {
                "parsed_ok": True, "proposal_supported": "YES",
                "proposal_necessary": "YES", "accepted": True,
                "reason": "The date completes the evidence.",
            },
        }
        values = post_features(row)
        self.assertEqual(set(values), set(FEATURE_NAMES))
        self.assertFalse(any("gold" in name for name in values))


if __name__ == "__main__":
    unittest.main()

