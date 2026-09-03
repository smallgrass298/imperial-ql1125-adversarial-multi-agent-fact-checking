from __future__ import annotations

import unittest

from game_theory_experiments_v7.config import ADVERSARY_ACTIONS, PROPOSER_ACTIONS
from game_theory_experiments_v7.fit_policy import (
    _build_type_payoff_table,
    _evidence_incomplete,
    _fit_a,
    _fit_one_belief,
    _fit_p,
    _select,
)


def synthetic_game(claims=15):
    rows = []
    for index in range(claims):
        true_label = index % 3
        for p_position, p_action in enumerate(PROPOSER_ACTIONS):
            p_correct = (index + p_position) % 4 != 0
            p_label = true_label if p_correct else (true_label + 1) % 3
            complete = (index + p_position) % 3 != 0
            p_evidence = [1, 2] if complete else [1]
            proposer = {
                "label": p_label,
                "evidence": p_evidence,
                "parsed_ok": True,
                "claim_components": "part one; part two",
                "evidence_links": "part one -> 1; part two -> 2",
                "reason": "Evidence one and evidence two cover the claim.",
            }
            for a_action in ADVERSARY_ACTIONS:
                if a_action == "A-LABEL":
                    gain = 0.8 if not p_correct else -0.4
                elif a_action == "A-EVIDENCE":
                    gain = 0.7 if not complete else -0.2
                else:
                    gain = 0.0
                rows.append({
                    "index": index,
                    "claim_key": f"claim-{index}",
                    "statement": f"Entity {index} and event {index + 1} happened after 2012.",
                    "numbered_ruling": "[1] Entity evidence.\n[2] Event evidence after 2012.\n[3] Other evidence.",
                    "p_view": {"indices": [1, 2, 3], "mean_relevance": 0.5},
                    "a_view": {"indices": [1, 2, 3], "mean_relevance": 0.5},
                    "p_action": p_action,
                    "a_action": a_action,
                    "proposer": proposer,
                    "adversary": {"protocol_valid": True},
                    "true_label": true_label,
                    "gold_evidence_sets": [[1, 2]],
                    "payoffs": {
                        "proposer_utility": 1.0 + float(p_correct) + 0.2 * float(complete) - 0.1 * max(gain, 0.0),
                        "adversary_utility": 1.0 + gain,
                    },
                })
    return rows


class TestFitSmoke(unittest.TestCase):
    def test_complete_fit_and_selection_pipeline(self):
        rows = synthetic_game()
        label_model, label_oof = _fit_one_belief(
            rows, lambda row: row["proposer"]["label"] != row["true_label"]
        )
        evidence_model, evidence_oof = _fit_one_belief(rows, _evidence_incomplete)
        a_model, validity_model = _fit_a(rows, label_oof, evidence_oof)
        table = _build_type_payoff_table(rows)
        p_model = _fit_p(
            rows, label_oof, evidence_oof, a_model, validity_model, table
        )
        selected, traces = _select(
            rows, label_model, evidence_model, p_model, a_model, validity_model, table
        )
        self.assertEqual(len(selected), 15)
        self.assertEqual(len(traces), 15)
        self.assertTrue(all(row["p_action"] in PROPOSER_ACTIONS for row in selected))
        self.assertTrue(all(row["a_action"] in ADVERSARY_ACTIONS for row in selected))
        self.assertTrue(all(abs(sum(trace["a_response"]["posterior_types"].values()) - 1.0) < 1e-9 for trace in traces))


if __name__ == "__main__":
    unittest.main()

