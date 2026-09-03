import csv
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multiagent import agents

from game_theory_experiments_v13_bonded_paj.collect_shared_p import (
    _completed_ids,
    attach_offline_targets,
    generate_shared_proposer,
    public_generation_parameters,
)
from game_theory_experiments_v13_bonded_paj.data import (
    EVIDENCE_FILTER_VERSION,
    build_nonleaking_numbered_ruling,
    claim_key,
    exact_claim_key,
    normalise_claim_text,
    offline_targets,
    prepare_clean_splits,
    public_view,
    sha256_text,
)
from game_theory_experiments_v13_bonded_paj.preflight import run_preflight


FIELDNAMES = (
    "article_id",
    "statement",
    "ruling",
    "annotated_label",
    "annotated_evidence",
)


def source_row(article_id, statement):
    return {
        "article_id": article_id,
        "statement": statement,
        "ruling": '["Evidence zero.", "Evidence one."]',
        "annotated_label": "true",
        "annotated_evidence": '{"0": ["0"]}',
    }


def write_tsv(path, statements):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, delimiter="\t")
        writer.writeheader()
        for index, statement in enumerate(statements):
            writer.writerow(source_row(str(index), statement))


class TestClaimIdentity(unittest.TestCase):
    def test_nfkc_casefold_whitespace_and_quotes_converge(self):
        left = "  \u201cStra\u00dfe\u201d\u00a0 IS\tHere  "
        right = '"STRASSE" is here'
        self.assertEqual(normalise_claim_text(left), '"strasse" is here')
        self.assertEqual(claim_key(left), claim_key(right))
        self.assertNotEqual(exact_claim_key(left), exact_claim_key(right))

    def test_strict_filter_removes_semantic_verdicts_and_keeps_indices(self):
        raw = (
            '["Background evidence.", '
            '"The claim is False.", '
            '"A dated public record gives the relevant number.", '
            '"We found the statement to be mostly correct."]'
        )
        numbered, visible, filtered = build_nonleaking_numbered_ruling(raw)
        self.assertEqual(visible, [0, 2])
        self.assertEqual(filtered, [1, 3])
        self.assertIn("[0] Background evidence.", numbered)
        self.assertIn("[2] A dated public record", numbered)
        self.assertNotIn("claim is False", numbered)

    def test_filter_keeps_questions_but_removes_question_with_answer(self):
        question = "We wanted to see if the claim is true."
        resolved = "We wondered if that was true, and it is."
        self.assertFalse(
            build_nonleaking_numbered_ruling(f'["{question}"]')[2]
        )
        self.assertEqual(
            build_nonleaking_numbered_ruling(f'["{resolved}"]')[2], [0]
        )


class TestCleanRawSplits(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.paths = {
            split: root / f"politihop_{split}.tsv"
            for split in ("train", "valid", "test")
        }
        write_tsv(
            self.paths["train"],
            [
                "Only Train",
                "Duplicate   Here",
                "duplicate here",
                "Train Valid",
                "Train Test",
            ],
        )
        write_tsv(
            self.paths["valid"],
            ["train valid", "Valid Test", "Only Valid", "only valid"],
        )
        write_tsv(
            self.paths["test"],
            ["train test", "valid test", "Only Test", "only test"],
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_raw_duplicates_and_all_three_cross_overlaps_are_reported(self):
        clean, report = prepare_clean_splits(self.paths)
        self.assertEqual(
            {key: value["claims"] for key, value in report["cross_split_overlap"].items()},
            {"train_valid": 1, "train_test": 1, "valid_test": 1},
        )
        self.assertEqual(report["splits"]["train"]["raw_rows"], 5)
        self.assertEqual(report["splits"]["train"]["within_split_duplicate_rows"], 1)
        self.assertEqual(report["splits"]["valid"]["within_split_duplicate_rows"], 1)
        self.assertEqual(report["splits"]["test"]["within_split_duplicate_rows"], 1)
        self.assertEqual({split: len(rows) for split, rows in clean.items()}, {
            "train": 2,
            "valid": 2,
            "test": 3,
        })
        self.assertEqual(
            report["clean_cross_split_overlap"],
            {"train_valid": 0, "train_test": 0, "valid_test": 0},
        )

    def test_first_source_row_is_retained_and_gold_is_separate(self):
        clean, _ = prepare_clean_splits(self.paths)
        duplicate = next(
            row for row in clean["train"]
            if row["claim_key"] == claim_key("duplicate here")
        )
        self.assertEqual(duplicate["statement"], "Duplicate   Here")
        self.assertIn("exact_claim_key", duplicate)
        public = public_view(duplicate)
        self.assertNotIn("offline_targets", public)
        self.assertNotIn("true_label", public)
        self.assertEqual(offline_targets(duplicate)["true_label"], 0)
        self.assertEqual(offline_targets(duplicate)["gold_evidence_sets"], [[0]])
        self.assertEqual(public["evidence_filter_version"], EVIDENCE_FILTER_VERSION)

    def test_duplicate_rows_preserve_distinct_gold_chains_as_alternatives(self):
        first = source_row("a", "One duplicated claim")
        second = source_row("b", "one duplicated claim")
        second["annotated_evidence"] = '{"0": ["1"]}'
        with self.paths["train"].open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, delimiter="\t")
            writer.writeheader()
            writer.writerows([first, second])
        write_tsv(self.paths["valid"], ["Only valid"])
        write_tsv(self.paths["test"], ["Only test"])

        clean, report = prepare_clean_splits(self.paths)
        self.assertEqual(len(clean["train"]), 1)
        target = offline_targets(clean["train"][0])
        self.assertEqual(target["gold_evidence_sets"], [[0], [1]])
        self.assertEqual(
            report["splits"]["train"]["source_rows_merged_into_clean_claims"],
            1,
        )
        self.assertEqual(report["splits"]["train"]["retained_gold_evidence_sets"], 2)

    def test_preflight_checks_the_same_disjoint_clean_data(self):
        result = run_preflight(self.paths)
        self.assertTrue(result["ok"])
        self.assertFalse(result["generator_has_gold_parameters"])
        self.assertEqual(result["clean_claims"], {"train": 2, "valid": 2, "test": 3})


class TestSharedProposerBoundary(unittest.TestCase):
    def test_generator_has_no_answer_key_parameter(self):
        parameters = set(public_generation_parameters())
        self.assertNotIn("gold", parameters)
        self.assertNotIn("true_label", parameters)
        self.assertNotIn("gold_evidence_sets", parameters)
        self.assertNotIn("targets", parameters)
        self.assertEqual(
            tuple(inspect.signature(generate_shared_proposer).parameters),
            public_generation_parameters(),
        )

    def test_unchanged_prompt_generates_once_and_scores_the_same_prompt(self):
        statement = "A public claim."
        evidence = "[0] Public evidence."
        expected_prompt = agents.proposer_prompt(statement, evidence)
        raw = (
            "VERDICT: True\n"
            "EVIDENCE_SENTENCES: [0]\n"
            "REASON: Sentence zero directly supports the claim."
        )

        def fake_scores(model, tokenizer, prompt, **kwargs):
            self.assertEqual(prompt, expected_prompt)
            self.assertEqual(kwargs["system_message"], agents.SYSTEM_MSG)
            return {
                "schema_version": "test",
                "labels": ["True", "Half-True", "False"],
                "normalized_log_scores": [-0.1, -2.0, -3.0],
                "probabilities": [0.8, 0.15, 0.05],
                "prompt_sha256": sha256_text(prompt),
            }

        with patch(
            "game_theory_experiments_v13_bonded_paj.collect_shared_p.common.generate",
            return_value=(raw, 101, 22),
        ) as generation, patch(
            "game_theory_experiments_v13_bonded_paj.collect_shared_p.score_label_continuations",
            side_effect=fake_scores,
        ) as scoring:
            record = generate_shared_proposer(
                object(),
                object(),
                statement=statement,
                numbered_ruling=evidence,
                visible_evidence_indices=[0],
                model_name="test-model",
                max_new_tokens=220,
            )

        generation.assert_called_once()
        scoring.assert_called_once()
        call = generation.call_args
        self.assertEqual(call.args[2], agents.SYSTEM_MSG)
        self.assertEqual(call.args[3], [{"role": "user", "content": expected_prompt}])
        self.assertFalse(call.kwargs["do_sample"])
        self.assertEqual(record["proposer"]["label"], 0)
        self.assertEqual(record["proposer"]["evidence"], [0])
        self.assertEqual(record["hashes"]["p_report_sha256"], sha256_text(raw))
        self.assertEqual(
            record["hashes"]["proposer_prompt_sha256"],
            sha256_text(expected_prompt),
        )
        self.assertEqual(record["model"], "test-model")
        self.assertEqual(record["confidence"], record["label_confidence"])
        self.assertEqual(
            record["p_report_hash"], record["hashes"]["p_report_sha256"]
        )

    def test_targets_are_attached_after_generation_without_mutation(self):
        generation = {
            "proposer": {"label": 0},
            "information_policy": {"generation_sees_gold": False},
        }
        attached = attach_offline_targets(
            generation,
            {"true_label": 0, "gold_evidence_sets": [[0, 1]]},
        )
        self.assertNotIn("offline_targets", generation)
        self.assertEqual(attached["offline_targets"]["gold_evidence_sets"], [[0, 1]])
        self.assertEqual(attached["true_label"], 0)
        self.assertEqual(attached["gold_evidence_sets"], [[0, 1]])
        self.assertTrue(
            attached["information_policy"]["targets_attached_only_after_generation"]
        )

    def test_unexecutable_original_p_fails_before_confidence_or_game(self):
        with patch(
            "game_theory_experiments_v13_bonded_paj.collect_shared_p.common.generate",
            return_value=("unstructured answer", 10, 2),
        ), patch(
            "game_theory_experiments_v13_bonded_paj.collect_shared_p.score_label_continuations"
        ) as scoring:
            with self.assertRaisesRegex(RuntimeError, "non-executable"):
                generate_shared_proposer(
                    object(),
                    object(),
                    statement="A claim",
                    numbered_ruling="[0] Evidence",
                    visible_evidence_indices=[0],
                    model_name="test-model",
                )
        scoring.assert_not_called()

    def test_resume_identity_rejects_duplicate_existing_rows(self):
        self.assertEqual(
            _completed_ids([{"rollout_id": "a"}, {"rollout_id": "b"}]),
            {"a", "b"},
        )
        with self.assertRaises(ValueError):
            _completed_ids([{"rollout_id": "a"}, {"rollout_id": "a"}])


if __name__ == "__main__":
    unittest.main()
