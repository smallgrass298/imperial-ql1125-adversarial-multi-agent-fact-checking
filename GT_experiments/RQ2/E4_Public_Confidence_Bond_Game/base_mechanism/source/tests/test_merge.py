from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from game_theory_experiments_v13_bonded_paj.merge_shards import merge


class TestMerge(unittest.TestCase):
    def test_complete_two_bond_game_and_p_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train_shard00-of-01.jsonl"
            rows = [
                {"rollout_id": f"r-{bond}", "claim_key": "c", "bond": bond,
                 "p_report_hash": "same"}
                for bond in ("P-HIGH-BOND", "P-LOW-BOND")
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = merge("game", "train", 1, root, root / "merged.jsonl")
            self.assertTrue(result["complete"])
            self.assertEqual(result["rows"], 2)

    def test_rejects_incomplete_game(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "valid_shard00-of-01.jsonl").write_text(json.dumps({
                "rollout_id": "r", "claim_key": "c", "bond": "P-HIGH-BOND",
                "p_report_hash": "same",
            }) + "\n")
            with self.assertRaises(RuntimeError):
                merge("game", "valid", 1, root, root / "merged.jsonl")


if __name__ == "__main__":
    unittest.main()

