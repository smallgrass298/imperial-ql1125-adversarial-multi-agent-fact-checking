from __future__ import annotations

import copy
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from game_theory_experiments_v4.runtime import append_jsonl
from game_theory_experiments_v13_bonded_paj.collect_matched_a3 import (
    _validate_existing,
    collect_gold_free,
    materialise_offline,
    normalise_shared_row,
    offline_gold,
    public_projection,
    report_hash,
    select_shard,
)
from multiagent import agents


P_RAW = """VERDICT: True
EVIDENCE_SENTENCES: [1, 2]
REASON: Sentences 1 and 2 support the full claim."""
A_RAW = """VERDICT: False
EVIDENCE_SENTENCES: [2, 3]
REASON: Sentence 3 contradicts the central date."""
J_RAW = """VERDICT: Half-True
EVIDENCE_SENTENCES: [1, 3]
REASON: Only one part of the claim is supported."""


def shared_row(index=0):
    proposer = {
        "role": "Proposer",
        "raw_output": P_RAW,
        "label": 0,
        "evidence": [1, 2],
        "reason": "Sentences 1 and 2 support the full claim.",
        "parsed_ok": True,
        "prompt_tokens": 100,
        "generated_tokens": 25,
        "latency_s": 0.5,
    }
    return {
        "split": "train",
        "index": index,
        "article_id": f"article-{index}",
        "claim_key": f"normalised-{index}",
        "exact_claim_key": f"exact-{index}",
        "statement": "The vote happened in 2014.",
        "numbered_ruling": "[1] The vote was planned.\n[2] It was held.\n[3] It was in 2016.",
        "visible_evidence_indices": [1, 2, 3],
        "filtered_verdict_sentence_indices": [],
        "evidence_filter_version": "v13_explicit_verdict_filter_1",
        "proposer": proposer,
        "p_report_hash": report_hash(proposer),
        "p_prompt_hash": "public-prompt-hash",
        "true_label": 1,
        "gold_evidence_sets": [[1, 3]],
    }


class TestSharedProposerIdentity(unittest.TestCase):
    def test_public_projection_removes_gold_and_preserves_exact_p(self):
        source = shared_row()
        original = copy.deepcopy(source["proposer"])
        public = public_projection(source, "train")
        self.assertNotIn("true_label", public)
        self.assertNotIn("gold_evidence_sets", public)
        self.assertEqual(public["proposer"], original)
        self.assertEqual(report_hash(public["proposer"]), source["p_report_hash"])

    def test_bad_source_hash_fails_before_generation(self):
        source = shared_row()
        source["p_report_hash"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "p_report_hash"):
            public_projection(source, "train")

    def test_nested_shared_p_provenance_schema_is_accepted(self):
        source = shared_row()
        source["clean_index"] = source.pop("index")
        source["offline_targets"] = {
            "true_label": source.pop("true_label"),
            "gold_evidence_sets": source.pop("gold_evidence_sets"),
        }
        source["hashes"] = {
            "p_report_sha256": source.pop("p_report_hash"),
            "proposer_prompt_sha256": source.pop("p_prompt_hash"),
        }
        canonical = normalise_shared_row(source)
        self.assertEqual(canonical["index"], 0)
        self.assertEqual(canonical["true_label"], 1)
        self.assertEqual(canonical["p_report_hash"], report_hash(source["proposer"]))
        self.assertEqual(public_projection(source, "train")["index"], 0)

    def test_generation_api_has_no_gold_arguments(self):
        parameters = inspect.signature(collect_gold_free).parameters
        self.assertNotIn("true_label", parameters)
        self.assertNotIn("gold_evidence_sets", parameters)
        self.assertNotIn("gold", parameters)


class TestOriginalA3Branch(unittest.TestCase):
    def test_uses_original_prompts_and_never_regenerates_p(self):
        source = shared_row()
        public = public_projection(source, "train")
        generated = [(A_RAW, 200, 30), (J_RAW, 250, 35)]
        with patch(
            "game_theory_experiments_v13_bonded_paj.collect_matched_a3.common.generate",
            side_effect=generated,
        ) as mocked:
            output = collect_gold_free(object(), object(), public)
        self.assertEqual(mocked.call_count, 2)
        p_block = agents.format_block(
            "Proposer", 0, [1, 2], source["proposer"]["reason"],
            ["True", "Half-True", "False"],
        )
        expected_a = agents.adversary_prompt(
            source["statement"], source["numbered_ruling"], p_block
        )
        self.assertEqual(mocked.call_args_list[0].args[3][0]["content"], expected_a)
        a_block = agents.format_block(
            "Adversary", 2, [2, 3], "Sentence 3 contradicts the central date.",
            ["True", "Half-True", "False"],
        )
        expected_j = agents.judge_prompt(
            source["statement"], source["numbered_ruling"],
            p_block + "\n\n" + a_block,
        )
        self.assertEqual(mocked.call_args_list[1].args[3][0]["content"], expected_j)
        self.assertEqual(output["proposer"], source["proposer"])
        self.assertEqual(output["matched_p_report_hash"], source["p_report_hash"])
        self.assertFalse(output["information_policy"]["proposer_regenerated"])

    def test_unparseable_judge_falls_back_to_shared_p(self):
        source = shared_row()
        with patch(
            "game_theory_experiments_v13_bonded_paj.collect_matched_a3.common.generate",
            side_effect=[(A_RAW, 10, 10), ("not a verdict", 10, 3)],
        ):
            output = collect_gold_free(
                object(), object(), public_projection(source, "train")
            )
        final = output["outcome"]["final"]
        self.assertTrue(final["judge_fallback_to_p"])
        self.assertEqual(final["label_source"], "P")
        self.assertEqual(final["label"], source["proposer"]["label"])
        self.assertEqual(final["evidence"], source["proposer"]["evidence"])

    def test_offline_metrics_are_attached_only_after_generation(self):
        source = shared_row()
        with patch(
            "game_theory_experiments_v13_bonded_paj.collect_matched_a3.common.generate",
            side_effect=[(A_RAW, 10, 10), (J_RAW, 10, 10)],
        ):
            generated = collect_gold_free(
                object(), object(), public_projection(source, "train")
            )
        self.assertNotIn("true_label", generated)
        output = materialise_offline(generated, offline_gold(source))
        self.assertEqual(output["phase"], "offline_materialised")
        self.assertEqual(output["true_label"], 1)
        self.assertIn("proposer", output["role_metrics"])
        self.assertIn("adversary", output["role_metrics"])
        self.assertIn("judge", output["role_metrics"])
        self.assertIn("evidence_f1", output["outcome"]["final"])


class TestResumeAndSharding(unittest.TestCase):
    def test_sharding_is_deterministic(self):
        rows = [shared_row(index) for index in range(6)]
        self.assertEqual(
            [row["index"] for row in select_shard(rows, 2, 1)], [1, 3, 5]
        )

    def test_existing_hash_mismatch_is_never_silently_resumed(self):
        source = shared_row()
        existing = [{
            "rollout_id": (
                f"v13-matched-a3:train:0:{source['p_report_hash'][:16]}"
            ),
            "index": 0,
            "p_report_hash": source["p_report_hash"],
            "matched_p_report_hash": "changed",
        }]
        with self.assertRaisesRegex(ValueError, "matched P hash"):
            _validate_existing(existing, {0: source})

    def test_jsonl_append_keeps_prior_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.jsonl"
            append_jsonl(path, {"rollout_id": "first"})
            append_jsonl(path, {"rollout_id": "second"})
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
