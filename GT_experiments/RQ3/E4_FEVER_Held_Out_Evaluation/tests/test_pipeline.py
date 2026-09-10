from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from FEVER_in_domain_framework.source.metrics import (
    evidence_prf_best_set, fever_correct, macro_f1,
)
from FEVER_in_domain_framework.source.protocol import (
    linear_score, parse_adversary, parse_judge, parse_proposer,
)
from FEVER_in_domain_framework.source.value_model import RidgeValueModel, hashed_text
from FEVER_in_domain_framework.source.analyze import (
    deploy_from_predictions, fit_value_models, group_cells, predict_claim,
)
from FEVER_in_domain_framework.source.config import A_ACTIONS, P_ACTIONS
from FEVER_in_domain_framework.source.data_pipeline import convert
from FEVER_in_domain_framework.source import merge


class PipelineTests(unittest.TestCase):
    def test_merge_uses_package_schema(self):
        self.assertEqual(merge.SCHEMA_VERSION, "fever-in-domain-paj-v1")

    def test_merge_executes_on_complete_p_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "train_shard00-of-01.jsonl"
            rows = [
                {
                    "schema_version": "fever-in-domain-paj-v1", "split": "train",
                    "claim_key": "claim", "index": 0, "p_action": action,
                    "rollout_id": f"id:{action}",
                }
                for action in P_ACTIONS
            ]
            shard.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "merged.jsonl"
            argv = [
                "merge", "--kind", "p", "--split", "train", "--num-shards", "1",
                "--input-dir", str(root), "--output", str(output),
            ]
            with patch.object(sys, "argv", argv):
                merge.main()
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 2)

    def test_gold_fields_are_offline_only(self):
        row = convert({
            "fever_id": 7, "claim": "A claim.", "numbered_evidence": "[0] Evidence.",
            "visible_evidence_indices": [0], "evidence_units": [], "true_label": 0,
            "label_text": "SUPPORTS", "gold_evidence_sets": [[0]],
        }, "train", 0)
        self.assertNotIn("label_text", row)
        self.assertNotIn("true_label", row)
        self.assertEqual(row["offline_targets"]["label_text"], "SUPPORTS")

    def test_binary_metrics(self):
        self.assertAlmostEqual(macro_f1([0, 0, 1, 1], [0, 1, 1, 1]), 11 / 15)
        self.assertEqual(evidence_prf_best_set([2, 3], [{1}, {2, 3}]), (1, 1, 1))
        self.assertTrue(fever_correct(0, 0, [2, 3, 8], [{2, 3}]))
        self.assertFalse(fever_correct(1, 0, [2, 3], [{2, 3}]))

    def test_proposer_parser_is_binary(self):
        report = parse_proposer(
            "VERDICT: SUPPORTS\nEVIDENCE_SENTENCES: [1, 3]\nREASON: Both facts follow.",
            [0, 1, 2, 3], "P-DIRECT",
        )
        self.assertTrue(report["parsed_ok"])
        self.assertEqual(report["label"], 0)
        invalid = parse_proposer(
            "VERDICT: Half-True\nEVIDENCE_SENTENCES: [1]\nREASON: Mixed.",
            [0, 1], "P-DIRECT",
        )
        self.assertFalse(invalid["parsed_ok"])

    def test_adversary_and_judge_parsers(self):
        proposer = {"label": 0, "evidence": [1], "parsed_ok": True}
        adversary = parse_adversary(
            "ACTION: LABEL_CHALLENGE\nVERDICT: REFUTES\n"
            "EVIDENCE_SENTENCES: [1, 2]\nTARGET_ATOMIC_FACT: the stated date\n"
            "COUNTEREVIDENCE_SENTENCES: [2]\nREASON: Sentence 2 gives another date.",
            proposer, [0, 1, 2], "A-LABEL-CHALLENGE",
        )
        self.assertTrue(adversary["parsed_ok"])
        judge = parse_judge(
            "X_SCORES: D=4, C=4, E=4, K=4, H=0\n"
            "Y_SCORES: D=2, C=2, E=2, K=2, H=1\nDECISION: X",
            "A", "P",
        )
        self.assertTrue(judge["parsed_ok"])
        self.assertGreater(linear_score(judge["scores"]["A"]), linear_score(judge["scores"]["P"]))

    def test_ridge_round_trip_shape(self):
        features = [hashed_text("alpha"), hashed_text("beta"), hashed_text("gamma")]
        model = RidgeValueModel.fit(features, [0.0, 1.0, 0.5], alpha=1.0)
        restored = RidgeValueModel.from_dict(model.to_dict())
        self.assertAlmostEqual(model.predict_one(features[0]), restored.predict_one(features[0]))

    def test_complete_matrix_can_fit_and_deploy(self):
        rows = []
        for claim_index in range(12):
            truth = claim_index % 2
            for p_action in P_ACTIONS:
                proposer = {
                    "label": truth if p_action == "P-DECOMPOSE" else 1 - truth,
                    "evidence": [0], "reason": "Evidence sentence zero.",
                    "parsed_ok": True, "protocol_valid": True,
                    "prompt_tokens": 10, "generated_tokens": 5,
                }
                for a_action in A_ACTIONS:
                    adversary = dict(proposer)
                    adversary.update({
                        "action": "ACCEPT" if a_action == "A-ACCEPT" else "NO_CHANGE",
                        "prompt_tokens": 0, "generated_tokens": 0,
                    })
                    rows.append({
                        "claim_key": f"claim-{claim_index}", "statement": f"Claim {claim_index}",
                        "numbered_ruling": "[0] Evidence.", "p_action": p_action,
                        "a_action": a_action, "proposer": proposer, "adversary": adversary,
                        "judge": None,
                        "offline_targets": {"true_label": truth, "gold_evidence_sets": [[0]]},
                    })
        grouped = group_cells(rows)
        p_models, a_models = fit_value_models(grouped)
        predictions = {key: predict_claim(cells, p_models, a_models) for key, cells in grouped.items()}
        selected = deploy_from_predictions(
            grouped, predictions, ("P-DIRECT", "A-ACCEPT"), 0.0, 0.0,
        )
        self.assertEqual(len(selected), 12)
        self.assertEqual(set(p_models), set(P_ACTIONS))
        self.assertEqual(set(a_models), set(A_ACTIONS))


if __name__ == "__main__":
    unittest.main()
