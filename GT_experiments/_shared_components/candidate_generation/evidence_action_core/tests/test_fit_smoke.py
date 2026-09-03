from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v7.collect_game import claim_key
from game_theory_experiments_v8_evidence_game.fit_policy import main
from game_theory_experiments_v8_evidence_game.parsing import synthetic_accept
from game_theory_experiments_v8_evidence_game.payoffs import materialise


def _cells(split, index):
    statement = f"Synthetic {split} claim {index}"
    proposer = {
        "label": index % 3, "evidence": [1, 3], "parsed_ok": True,
        "reason": "synthetic reason", "claim_components": "one;two", "evidence_links": "one->1",
        "prompt_tokens": 10, "generated_tokens": 10,
    }
    proposer.update(role_evidence_metrics(proposer, [{1, 2}], {1, 2, 3}))
    base = {
        "schema_version": "8.0", "split": split, "index": index,
        "claim_key": claim_key(statement), "article_id": f"{split}-{index}",
        "statement": statement, "numbered_ruling": "[1] one fact.\n[2] two fact.\n[3] unrelated.",
        "true_label": index % 3, "gold_evidence_sets": [[1, 2]],
        "visible_evidence_indices": [1, 2, 3], "p_action": "P-FALSIFY",
        "p_view": {"indices": [1, 2, 3], "mean_relevance": .3},
        "a_view": {"indices": [1, 2, 3]}, "proposer": proposer, "model": "synthetic",
    }
    result = []
    actions = {
        "A-ACCEPT": (synthetic_accept(proposer), None),
        "A-LABEL": ({"strategy": "A-LABEL", "audit_decision": "PASS", "label": proposer["label"], "add_evidence": [], "remove_evidence": [], "protocol_valid": True, "prompt_tokens": 2, "generated_tokens": 2}, None),
        "A-COMPLETE": ({"strategy": "A-COMPLETE", "audit_decision": "PROPOSE", "label": proposer["label"], "add_evidence": [2], "remove_evidence": [], "protocol_valid": True, "prompt_tokens": 2, "generated_tokens": 2}, {"accepted": True, "reason": "yes", "prompt_tokens": 2, "generated_tokens": 2}),
        "A-PRUNE": ({"strategy": "A-PRUNE", "audit_decision": "PROPOSE", "label": proposer["label"], "add_evidence": [], "remove_evidence": [3], "protocol_valid": True, "prompt_tokens": 2, "generated_tokens": 2}, {"accepted": True, "reason": "yes", "prompt_tokens": 2, "generated_tokens": 2}),
    }
    for action, (adversary, arbiter) in actions.items():
        row = dict(base)
        row.update({"rollout_id": f"v8:{split}:{index}:{action}", "a_action": action, "adversary": adversary, "arbiter": arbiter})
        result.append(materialise(row))
    return result


class TestFitSmoke(unittest.TestCase):
    def test_complete_fit_writes_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = [row for index in range(15) for row in _cells("train", index)]
            valid = [row for index in range(100, 106) for row in _cells("valid", index)]
            train_path, valid_path = root / "train.jsonl", root / "valid.jsonl"
            train_path.write_text("".join(json.dumps(row) + "\n" for row in train))
            valid_path.write_text("".join(json.dumps(row) + "\n" for row in valid))
            a3 = [{
                "statement": f"Synthetic valid claim {index}", "true_label": index % 3,
                "pred_label": index % 3, "ev_prec": .5, "ev_rec": .5,
                "ev_f1": .5, "fever_ok": False,
            } for index in range(100, 106)]
            a3_path = root / "a3.json"
            a3_path.write_text(json.dumps(a3))
            artifact = root / "artifacts"
            argv = ["fit", "--train", str(train_path), "--valid", str(valid_path),
                    "--artifact-dir", str(artifact), "--a3-records", str(a3_path)]
            with patch.object(sys, "argv", argv):
                main()
            policy = json.loads((artifact / "policy.json").read_text())
            self.assertEqual(policy["schema_version"], "8.0")
            self.assertIn("a_value_model", policy)
            self.assertIn("noisy_evidence", policy["belief_models"])


if __name__ == "__main__":
    unittest.main()

