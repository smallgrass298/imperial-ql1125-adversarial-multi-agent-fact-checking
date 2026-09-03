from __future__ import annotations

import unittest

from game_theory_experiments_v9_p_strategy_audit.audit import (
    aggregate,
    fit_pair_router,
    p_groups,
    p_result,
    utility,
    view_audit,
)
from game_theory_experiments_v9_p_strategy_audit.config import PAYOFF_PROFILES


def synthetic_records(claims=30):
    rows = []
    actions = ("P-DECOMPOSE", "P-CHAIN", "P-FALSIFY")
    for index in range(claims):
        true_label = index % 3
        for action in actions:
            if action == "P-DECOMPOSE":
                correct = index % 2 == 0
            elif action == "P-CHAIN":
                correct = index % 2 == 1
            else:
                correct = index % 5 != 0
            label = true_label if correct else (true_label + 1) % 3
            evidence = [1, 2] if correct else [1]
            rows.append({
                "split": "train",
                "index": index,
                "claim_key": f"claim-{index}",
                "statement": (
                    f"Entity {index} happened before 2012."
                    if index % 2 == 0 else f"Entity {index} and event happened."
                ),
                "numbered_ruling": "[1] Entity evidence.\n[2] Date evidence.\n[3] Other.",
                "true_label": true_label,
                "gold_evidence_sets": [[1, 2]],
                "visible_evidence_indices": [1, 2, 3],
                "p_action": action,
                "a_action": "A-ACCEPT",
                "p_view": {
                    "kind": "complete_proof_board",
                    "indices": [1, 2, 3],
                    "pool_size": 3,
                    "mean_relevance": 0.5,
                },
                "proposer": {
                    "label": label,
                    "evidence": evidence,
                    "parsed_ok": True,
                },
            })
    return rows


class TestPAudit(unittest.TestCase):
    def test_ignores_non_accept_old_a_rows(self):
        rows = synthetic_records(2)
        extra = dict(rows[0])
        extra["a_action"] = "A-LABEL"
        groups = p_groups(rows + [extra])
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups[0]), 3)

    def test_view_and_linear_utility(self):
        groups = p_groups(synthetic_records(2))
        self.assertTrue(view_audit(groups)["complete_nonleaking_pool_confirmed"])
        result = p_result(groups[0]["P-DECOMPOSE"])
        value = utility(result, PAYOFF_PROFILES["reference"])
        self.assertGreater(value, 0.0)
        self.assertEqual(aggregate([result])["n"], 1)

    def test_router_is_grouped_and_gold_free_at_inference(self):
        groups = p_groups(synthetic_records(30))
        train = {key: value for key, value in groups.items() if key < 20}
        valid = {key: value for key, value in groups.items() if key >= 20}
        result = fit_pair_router(
            train, valid, ("P-DECOMPOSE", "P-CHAIN"),
            PAYOFF_PROFILES["reference"],
        )
        self.assertEqual(result["model"]["actions"], ["P-DECOMPOSE", "P-CHAIN"])
        self.assertEqual(result["validation_dynamic"]["n"], 10)
        self.assertEqual(sum(result["validation_action_counts"].values()), 10)


if __name__ == "__main__":
    unittest.main()
