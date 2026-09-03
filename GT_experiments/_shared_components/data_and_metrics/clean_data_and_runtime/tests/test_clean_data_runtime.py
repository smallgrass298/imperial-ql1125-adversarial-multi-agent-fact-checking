from __future__ import annotations

import unittest

from game_theory_experiments_v2.metrics import role_evidence_metrics
from game_theory_experiments_v6_1.evidence_views import adversary_view, proposer_view
from game_theory_experiments_v6_1.learning import ActionValueModel, BeliefModel, softmax
from game_theory_experiments_v6_1.fit_policy import (
    _choose_a, _fit_a, _fit_belief, _fit_p, _select, _validation_gate_checks,
)
from game_theory_experiments_v6_1.config import ADVERSARY_ACTIONS, PROPOSER_ACTIONS
from game_theory_experiments_v6_1.parsing import synthetic_accept
from game_theory_experiments_v6_1.payoffs import materialise, resolve_final
from game_theory_experiments_v6_1.prompts import adversary_prompt, proposer_prompt


RULING = "\n".join([
    "[0] Alice was born in London in 1990.",
    "[1] Alice won the regional contest in 2019.",
    "[2] She did not win the national contest in 2020.",
    "[3] However, a report incorrectly called the regional contest national.",
    "[4] The official record lists Bob as the 2020 winner.",
])


def role(label, evidence, **extra):
    value = {
        "label": label, "evidence": evidence, "reason": "reason", "parsed_ok": True,
        "prompt_tokens": 10, "generated_tokens": 5, "latency_s": 0.1,
        "invalid_citations": {"rate": 0.0, "count": 0},
        "evidence_precision": 1.0, "evidence_recall": 1.0, "evidence_f1": 1.0,
    }
    value.update(extra)
    return value


class TestEvidenceViews(unittest.TestCase):
    def test_default_proposer_view_keeps_the_complete_board(self):
        view = proposer_view("Alice won a contest.", RULING)
        self.assertEqual(view["indices"], [0, 1, 2, 3, 4])

    def test_views_use_no_gold_and_are_role_conditioned(self):
        statement = "Alice won the national contest in 2020."
        p = proposer_view(statement, RULING, limit=3)
        proposal = role(0, [1], claim_components="winner; year")
        a = adversary_view(statement, RULING, proposal, limit=4)
        self.assertNotIn("gold", str(p).lower())
        self.assertNotIn("gold", str(a).lower())
        self.assertIn(1, a["indices"])
        self.assertNotEqual(p["indices"], a["indices"])

    def test_prompts_never_receive_gold(self):
        p = proposer_prompt("P-DIRECT", "claim", RULING)
        a = adversary_prompt("A-COUNTER", "claim", RULING, "public report")
        self.assertNotIn("gold", p.lower())
        self.assertNotIn("gold", a.lower())


class TestActionsAndPayoffs(unittest.TestCase):
    def test_accept_is_a_zero_call_action(self):
        accept = synthetic_accept(role(2, [2, 4]))
        self.assertEqual(accept["prompt_tokens"], 0)
        self.assertEqual(accept["audit_decision"], "ACCEPT")

    def test_valid_correction_is_rewarded(self):
        proposer = role(0, [1])
        adversary = role(2, [2, 4], audit_decision="CHALLENGE", protocol_valid=True)
        arbiter = role(2, [2, 4], source="A")
        record = {
            "true_label": 2,
            "gold_evidence_sets": [[2, 4]],
            "visible_evidence_indices": [0, 1, 2, 3, 4],
            "p_action": "P-DIRECT", "a_action": "A-COUNTER",
            "proposer": proposer, "adversary": adversary, "arbiter": arbiter,
        }
        output = materialise(record)
        self.assertTrue(output["outcome"]["events"]["valid_correction"])
        self.assertEqual(output["outcome"]["final"]["source"], "A")
        self.assertGreater(output["payoffs"]["adversary_utility"], 1.0)

    def test_invalid_a_cannot_be_adopted(self):
        record = {
            "a_action": "A-LABEL",
            "proposer": role(0, [0]),
            "adversary": role(2, [2], protocol_valid=False),
            "arbiter": role(2, [2], source="A"),
        }
        self.assertEqual(resolve_final(record)["source"], "J")

    def test_same_label_evidence_repair_gets_continuous_gain(self):
        proposer = role(2, [2])
        proposer.update(evidence_precision=1.0, evidence_recall=0.5, evidence_f1=2 / 3)
        adversary = role(
            2, [2, 4], audit_decision="REPAIR", protocol_valid=True,
            evidence_precision=1.0, evidence_recall=1.0, evidence_f1=1.0,
        )
        arbiter = role(2, [2, 4], source="A")
        output = materialise({
            "true_label": 2,
            "gold_evidence_sets": [[2, 4]],
            "visible_evidence_indices": [0, 1, 2, 3, 4],
            "p_action": "P-DIRECT", "a_action": "A-MISSING",
            "proposer": proposer, "adversary": adversary, "arbiter": arbiter,
        })
        self.assertTrue(output["outcome"]["events"]["helpful_repair"])
        self.assertGreater(output["outcome"]["events"]["evidence_gain"], 0.0)


class TestLearning(unittest.TestCase):
    def test_belief_model_learns_separable_error_signal(self):
        rows = [{"x": 0.0}, {"x": 0.1}, {"x": 0.9}, {"x": 1.0}] * 20
        targets = [0, 0, 1, 1] * 20
        model = BeliefModel(["x"]).fit(rows, targets, steps=800, learning_rate=0.08)
        self.assertLess(model.predict({"x": 0.1}), model.predict({"x": 0.9}))

    def test_action_values_control_deployed_action(self):
        examples = []
        for value in (0.0, 1.0):
            examples.extend([
                {"features": {"x": value}, "action": "accept", "target": 1.0 - value},
                {"features": {"x": value}, "action": "audit", "target": value},
            ] * 20)
        model = ActionValueModel(["accept", "audit"], ["x"], alpha=0.1).fit(examples)
        self.assertGreater(model.predict({"x": 0.0})["accept"], model.predict({"x": 0.0})["audit"])
        self.assertGreater(model.predict({"x": 1.0})["audit"], model.predict({"x": 1.0})["accept"])
        self.assertAlmostEqual(sum(softmax(model.predict({"x": 0.5}), 0.2).values()), 1.0)

    def test_relative_a_router_requires_positive_gain(self):
        self.assertEqual(_choose_a({
            "A-ACCEPT": 0.0, "A-LABEL": -0.2, "A-COUNTER": 0.01, "A-MISSING": -0.1,
        }), "A-ACCEPT")
        self.assertEqual(_choose_a({
            "A-ACCEPT": 0.0, "A-LABEL": -0.2, "A-COUNTER": 0.20, "A-MISSING": 0.05,
        }), "A-COUNTER")

    def test_end_to_end_policy_fit_uses_saved_payoffs(self):
        records = []
        for index in range(10):
            for p_index, p_action in enumerate(PROPOSER_ACTIONS):
                p_label = 2 if p_index == index % len(PROPOSER_ACTIONS) else 0
                proposer = role(p_label, [2], claim_components="one; two")
                for a_index, a_action in enumerate(ADVERSARY_ACTIONS):
                    a_utility = 1.0 if a_index == (index + p_index) % len(ADVERSARY_ACTIONS) else 0.0
                    p_utility = 1.0 if p_label == 2 else 0.1
                    records.append({
                        "index": index,
                        "claim_key": f"claim-{index}",
                        "statement": f"Claim {index} has number {index}.",
                        "numbered_ruling": RULING,
                        "true_label": 2,
                        "p_action": p_action,
                        "a_action": a_action,
                        "p_view": {"indices": [0, 1, 2], "pool_size": 5, "mean_relevance": 0.5},
                        "a_view": {"indices": [1, 2, 3, 4], "pool_size": 5, "mean_relevance": 0.5},
                        "proposer": proposer,
                        "payoffs": {"proposer_utility": p_utility, "adversary_utility": a_utility},
                        "outcome": {
                            "final": {**role(p_label, [2]), "source": "P"},
                            "fever_ok": p_label == 2,
                            "events": {
                                "agreement": True, "challenge": False, "valid_correction": False,
                                "correct_accept": p_label == 2, "baseless_challenge": False,
                                "missed_error": p_label != 2, "ineffective_challenge": False,
                                "beneficial_final_change": False, "harmful_final_change": False,
                                "helpful_repair": False, "protocol_invalid": False,
                            },
                            "total_tokens": 10,
                        },
                    })
        belief, oof = _fit_belief(records)
        a_model = _fit_a(records, oof)
        p_model = _fit_p(records, a_model, oof)
        selected, traces = _select(records, belief, p_model, a_model)
        self.assertEqual(len(selected), 10)
        self.assertEqual(len(traces), 10)
        self.assertTrue(all(row["p_action"] in PROPOSER_ACTIONS for row in selected))
        self.assertTrue(all(row["a_action"] in ADVERSARY_ACTIONS for row in selected))


class TestSafetyGate(unittest.TestCase):
    def test_evidence_regression_blocks_test_even_when_accuracy_improves(self):
        fixed = {
            "accuracy": 0.80, "macro_f1": 0.65, "evidence_f1": 0.50,
            "fever_joint": 0.40, "mean_joint_utility": 1.0,
        }
        p_only = {
            "accuracy": 0.80, "macro_f1": 0.65, "evidence_f1": 0.50,
            "fever_joint": 0.40,
        }
        dynamic = {
            "accuracy": 0.85, "macro_f1": 0.68, "evidence_f1": 0.45,
            "fever_joint": 0.35, "mean_joint_utility": 1.1,
            "behaviour": {"protocol_invalid_rate": 0.0},
            "p_action_counts": {"P-DIRECT": 5, "P-COVERAGE": 5},
            "a_action_counts": {"A-ACCEPT": 5, "A-MISSING": 5},
        }
        checks = _validation_gate_checks(dynamic, fixed, p_only)
        self.assertFalse(checks["evidence_f1_not_worse_than_fixed"])
        self.assertFalse(checks["fever_not_worse_than_dynamic_p_only"])
        self.assertFalse(all(checks.values()))


if __name__ == "__main__":
    unittest.main()
