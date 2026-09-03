from __future__ import annotations

import copy
import unittest

from game_theory_experiments_v13_bonded_paj.collect_game import (
    _expected_cells,
    _validate_existing,
    proposer_block,
)


def shared_row():
    proposer = {
        "raw_output": "VERDICT: True\nEVIDENCE_SENTENCES: [1]\nREASON: r",
        "label": 0,
        "evidence": [1],
        "reason": "r",
        "parsed_ok": True,
    }
    import hashlib
    report_hash = hashlib.sha256(proposer["raw_output"].encode()).hexdigest()
    return {
        "split": "train",
        "claim_key": "claim-1",
        "proposer": proposer,
        "p_report_hash": report_hash,
        "evidence_filter_version": "filter-1",
    }


class TestSharedProposerUse(unittest.TestCase):
    def test_rendering_does_not_mutate_cached_proposer(self):
        proposer = {
            "raw_output": "VERDICT: True\nEVIDENCE_SENTENCES: [1]\nREASON: r",
            "label": 0,
            "evidence": [1],
            "reason": "r",
            "parsed_ok": True,
        }
        before = copy.deepcopy(proposer)
        block = proposer_block(proposer)
        self.assertEqual(proposer, before)
        self.assertIn("VERDICT: True", block)

    def test_resume_rejects_stale_or_unexpected_cells(self):
        shared = shared_row()
        expected = _expected_cells([shared], "train")
        rollout_id = next(iter(expected))
        _, bond = expected[rollout_id]
        valid = {
            "rollout_id": rollout_id,
            "split": "train",
            "claim_key": "claim-1",
            "bond": bond,
            "p_report_hash": shared["p_report_hash"],
            "proposer": shared["proposer"],
            "evidence_filter_version": "filter-1",
        }
        self.assertEqual(_validate_existing([valid], expected, "train"), {rollout_id})
        stale = copy.deepcopy(valid)
        stale["p_report_hash"] = "stale"
        with self.assertRaisesRegex(ValueError, "P hash"):
            _validate_existing([stale], expected, "train")
        outside = copy.deepcopy(valid)
        outside["rollout_id"] = "outside"
        with self.assertRaisesRegex(ValueError, "outside"):
            _validate_existing([outside], expected, "train")


if __name__ == "__main__":
    unittest.main()
