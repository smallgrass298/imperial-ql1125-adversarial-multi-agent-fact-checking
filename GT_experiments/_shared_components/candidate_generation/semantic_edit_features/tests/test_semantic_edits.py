import unittest

import numpy as np

from game_theory_experiments_v8_6_semantic_edits.embeddings import (
    claim_parts, normalise_text, text_key,
)
from game_theory_experiments_v8_6_semantic_edits.features import (
    FEATURE_NAMES, SemanticCache, edit_features,
)


class TestSemanticEdits(unittest.TestCase):
    def row(self):
        return {
            "statement": "Alice won the election and received 60 percent.",
            "numbered_ruling": "[1] Alice won the election.\n[2] Alice received 60 percent.\n[3] Bob was interviewed.",
            "visible_evidence_indices": [1, 2, 3],
            "proposer": {
                "evidence": [1, 3],
                "reason": "Alice won, but the percentage needs checking.",
                "claim_components": "Alice won; Alice received 60 percent",
            },
        }

    def cache(self, row):
        texts = {
            row["statement"], row["proposer"]["reason"],
            row["proposer"]["claim_components"], *claim_parts(row),
            "Alice won the election.", "Alice received 60 percent.",
            "Bob was interviewed.",
        }
        values = {}
        for index, text in enumerate(sorted(texts)):
            vector = np.zeros(8, dtype=np.float32)
            vector[index % 8] = 1.0
            values[text_key(normalise_text(text))] = vector
        return SemanticCache(values)

    def test_feature_schema_contains_no_gold(self):
        self.assertFalse(any("gold" in name.lower() for name in FEATURE_NAMES))

    def test_add_and_remove_features_are_finite(self):
        row = self.row()
        cache = self.cache(row)
        for action, index in (("ADD", 2), ("REMOVE", 3)):
            values = edit_features(row, index, action, cache)
            self.assertEqual(set(values), set(FEATURE_NAMES))
            self.assertTrue(all(np.isfinite(value) for value in values.values()))

    def test_claim_parts_are_nonempty(self):
        self.assertGreaterEqual(len(claim_parts(self.row())), 2)


if __name__ == "__main__":
    unittest.main()
