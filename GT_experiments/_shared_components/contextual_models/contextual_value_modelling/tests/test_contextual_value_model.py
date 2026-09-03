from __future__ import annotations

import unittest

from game_theory_experiments_v7.config import ADVERSARY_ACTIONS, PROPOSER_ACTIONS
from game_theory_experiments_v7.features import CLAIM_FEATURE_NAMES, claim_features
from game_theory_experiments_v7.fit_policy import _a_response, _gate, _posterior_types
from game_theory_experiments_v7.parsing import synthetic_accept
from game_theory_experiments_v7.payoffs import materialise, resolve_final


class DummyModel:
    def __init__(self, values):
        self.values = values

    def predict(self, features):
        return dict(self.values)


class TestDesign(unittest.TestCase):
    def test_strategy_sets_are_factorised(self):
        self.assertEqual(set(PROPOSER_ACTIONS), {"P-DECOMPOSE", "P-CHAIN", "P-FALSIFY"})
        self.assertEqual(set(ADVERSARY_ACTIONS), {"A-ACCEPT", "A-LABEL", "A-EVIDENCE"})

    def test_router_features_are_small_and_interpretable(self):
        self.assertLessEqual(len(CLAIM_FEATURE_NAMES), 20)
        self.assertFalse(any("hash" in name or "embedding" in name for name in CLAIM_FEATURE_NAMES))
        values = claim_features("A and B happened after 2012.", "[1] A happened in 2010.\n[2] B did not happen.", {"indices": [1, 2], "mean_relevance": 0.4})
        self.assertEqual(set(values), set(CLAIM_FEATURE_NAMES))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in values.values()))

    def test_hidden_type_posterior_sums_to_one(self):
        values = _posterior_types(0.3, 0.7)
        self.assertEqual(len(values), 4)
        self.assertAlmostEqual(sum(values.values()), 1.0)

    def test_a_requires_gain_and_valid_protocol(self):
        contribution = DummyModel({"A-ACCEPT": 0.0, "A-LABEL": 0.5, "A-EVIDENCE": 0.4})
        validity = DummyModel({"A-ACCEPT": 1.0, "A-LABEL": 0.4, "A-EVIDENCE": 0.95})
        response = _a_response(
            contribution, validity, {}, {}, _posterior_types(0.5, 0.5), "P-CHAIN"
        )
        self.assertEqual(response["selected"], "A-EVIDENCE")
        self.assertEqual(response["probabilities"]["A-LABEL"], 0.0)

    def test_factorised_final_can_keep_label_and_use_a_evidence(self):
        record = {
            "a_action": "A-EVIDENCE",
            "proposer": {"label": 2, "evidence": [1], "reason": "p"},
            "adversary": {"label": 2, "evidence": [1, 2], "protocol_valid": True},
            "arbiter": {
                "parsed_ok": True, "citations_valid": True,
                "label_source": "P", "evidence_source": "USE_A_EDIT",
                "label": 2, "evidence": [1, 2], "reason": "combined",
            },
        }
        final = resolve_final(record)
        self.assertEqual(final["label_source"], "P")
        self.assertEqual(final["evidence_source"], "A")
        self.assertEqual(final["evidence"], [1, 2])

    def test_invalid_audit_cannot_change_final(self):
        record = {
            "a_action": "A-LABEL",
            "proposer": {"label": 2, "evidence": [1], "reason": "p"},
            "adversary": {"label": 0, "evidence": [2], "protocol_valid": False},
            "arbiter": {
                "parsed_ok": True, "citations_valid": True,
                "label_source": "A", "evidence_source": "USE_A_EDIT",
                "label": 0, "evidence": [2], "reason": "bad audit",
            },
        }
        final = resolve_final(record)
        self.assertEqual(final["label_source"], "P")
        self.assertEqual(final["label"], 2)
        self.assertEqual(final["evidence"], [1])

    def test_actual_contribution_reward_is_positive_for_repair(self):
        proposer = {
            "label": 2, "evidence": [1], "reason": "p", "parsed_ok": True,
            "evidence_precision": 1.0, "evidence_recall": 0.5, "evidence_f1": 2 / 3,
            "invalid_citations": {"rate": 0.0}, "prompt_tokens": 0, "generated_tokens": 0,
        }
        adversary = {
            "label": 2, "evidence": [1, 2], "protocol_valid": True,
            "prompt_tokens": 0, "generated_tokens": 0,
        }
        row = materialise({
            "a_action": "A-EVIDENCE", "proposer": proposer, "adversary": adversary,
            "arbiter": {
                "parsed_ok": True, "citations_valid": True, "label_source": "P",
                "evidence_source": "USE_A_EDIT", "label": 2, "evidence": [1, 2],
                "reason": "repair", "prompt_tokens": 0, "generated_tokens": 0,
            },
            "true_label": 2, "gold_evidence_sets": [[1, 2]],
            "visible_evidence_indices": [1, 2],
        })
        self.assertGreater(row["payoffs"]["a_actual_contribution"]["evidence_f1_delta"], 0.0)
        self.assertGreater(row["payoffs"]["a_local"], 0.0)

    def test_failed_dynamic_gate_blocks_test(self):
        dynamic = {
            "mean_joint_utility": 1.1, "accuracy": 0.8, "macro_f1": 0.7,
            "evidence_f1": 0.5, "fever_joint": 0.4,
            "p_action_counts": {"P-CHAIN": 10},
            "a_action_counts": {"A-ACCEPT": 8, "A-EVIDENCE": 2},
            "behaviour": {"protocol_invalid_rate": 0.0, "mean_label_delta": 0.0, "mean_evidence_f1_delta": 0.01},
        }
        fixed = {"mean_joint_utility": 1.0, "accuracy": 0.8, "macro_f1": 0.7, "evidence_f1": 0.5, "fever_joint": 0.4}
        p_only = {"accuracy": 0.8, "macro_f1": 0.7, "evidence_f1": 0.49, "fever_joint": 0.39}
        deviation = {"mean_p_unilateral_deviation_gain": 0.1, "mean_a_unilateral_deviation_gain": 0.1}
        a3 = {"accuracy": 0.8, "macro_f1": 0.7, "evidence_f1": 0.5, "fever_joint": 0.4}
        checks = _gate(dynamic, fixed, p_only, deviation, a3)
        self.assertFalse(checks["p_policy_is_dynamic"])
        self.assertFalse(all(checks.values()))

    def test_accept_is_zero_call(self):
        role = synthetic_accept({"label": 0, "evidence": [1]})
        self.assertEqual(role["prompt_tokens"] + role["generated_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
