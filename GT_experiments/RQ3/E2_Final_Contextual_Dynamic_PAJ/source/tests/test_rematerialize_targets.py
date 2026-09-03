import unittest

from game_theory_experiments_v15_final_dynamic_paj.rematerialize_targets import (
    rematerialize_rows,
)


class RematerializeTargetsTests(unittest.TestCase):
    def test_only_offline_targets_change_and_alternative_chains_stay_separate(self):
        original = {
            "claim_key": "claim-a",
            "statement": "A claim",
            "proposer": {"label": 0, "evidence": [0], "reason": "unchanged"},
            "offline_targets": {"true_label": 0, "gold_evidence_sets": [[0]]},
        }
        targets = {
            "claim-a": {"true_label": 0, "gold_evidence_sets": [[0], [1, 2]]}
        }
        rows, changed = rematerialize_rows([original], targets)
        self.assertEqual(changed, 1)
        self.assertEqual(rows[0]["offline_targets"]["gold_evidence_sets"], [[0], [1, 2]])
        self.assertEqual(rows[0]["proposer"], original["proposer"])
        self.assertEqual(original["offline_targets"]["gold_evidence_sets"], [[0]])


if __name__ == "__main__":
    unittest.main()
