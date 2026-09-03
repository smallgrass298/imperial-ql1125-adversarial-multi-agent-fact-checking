from __future__ import annotations

import unittest

from game_theory_paper_finalization.finalize import matrix_integrity, paired_bootstrap_claim
from game_theory_experiments_v15_final_dynamic_paj.config import A_ACTIONS, P_ACTIONS


def metric_report(label=0, evidence_f1=.5):
    return {
        "label": label,
        "evidence_precision": evidence_f1,
        "evidence_recall": evidence_f1,
        "evidence_f1": evidence_f1,
        "fever_ok": True,
    }


class FinalizationTests(unittest.TestCase):
    def test_paired_bootstrap_identical_including_macro_f1(self):
        values = {
            "a": {"report": metric_report(0), "true_label": 0},
            "b": {"report": metric_report(1), "true_label": 2},
            "c": {"report": metric_report(2), "true_label": 2},
        }
        result = paired_bootstrap_claim(values, values, iterations=100, seed=1)
        for metric in result["metrics"].values():
            self.assertEqual(metric["observed_delta"], 0.0)
            self.assertEqual(metric["bootstrap_95_ci"], [0.0, 0.0])

    def test_matrix_integrity_detects_duplicate_and_inconsistent_p(self):
        rows = []
        for p_action in P_ACTIONS:
            for index, a_action in enumerate(A_ACTIONS):
                rows.append({
                    "claim_key": "c1",
                    "p_action": p_action,
                    "a_action": a_action,
                    "proposer": {"raw_output": f"{p_action}-{index if p_action == P_ACTIONS[0] else 0}"},
                })
        audit = matrix_integrity(rows, "validation")
        self.assertFalse(audit["passed"])
        self.assertFalse(audit["checks"]["same_p_report_across_a_actions"])
        rows.append(dict(rows[0]))
        audit = matrix_integrity(rows, "validation")
        self.assertFalse(audit["checks"]["no_duplicate_cells"])

if __name__ == "__main__":
    unittest.main()
