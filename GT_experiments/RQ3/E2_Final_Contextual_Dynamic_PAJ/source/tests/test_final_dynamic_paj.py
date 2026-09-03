from __future__ import annotations

import inspect
import unittest
from pathlib import Path

import numpy as np

from game_theory_experiments_v15_final_dynamic_paj import analyze
from game_theory_experiments_v15_final_dynamic_paj.config import A_ACTIONS, P_ACTIONS
from game_theory_experiments_v15_final_dynamic_paj.payoff import materialise, resolve_public
from game_theory_experiments_v15_final_dynamic_paj.preflight import audit as preflight_audit
from game_theory_experiments_v15_final_dynamic_paj.model_heterogeneity_audit import audit as model_heterogeneity_audit
from game_theory_experiments_v15_final_dynamic_paj.prompts import adversary_prompt, proposer_prompt, reordered_evidence
from game_theory_experiments_v15_final_dynamic_paj.protocol import parse_adversary, parse_judge
from game_theory_experiments_v15_final_dynamic_paj.value_model import RidgeValueModel, stable_fold


def report(label=0, evidence=(0,), role="Proposer"):
    return {
        "role": role,
        "label": label,
        "evidence": list(evidence),
        "reason": "Evidence supports this report.",
        "parsed_ok": True,
        "protocol_valid": True,
        "prompt_tokens": 100,
        "generated_tokens": 20,
    }


def cell(p_action="P-DIRECT", a_action="A-ACCEPT", p_label=0, a_label=0, winner="P"):
    p = report(p_label, role="Proposer")
    a = report(a_label, role="Adversary")
    a.update({"strategy": a_action, "action": "ACCEPT" if a_action == "A-ACCEPT" else a_action[2:]})
    judge = None
    if a_action != "A-ACCEPT":
        judge = {
            "parsed_ok": True,
            "selected_side": winner,
            "p_linear_score": 2.0,
            "a_linear_score": 3.0 if winner == "A" else 1.0,
            "prompt_tokens": 30,
            "generated_tokens": 10,
        }
    return {
        "claim_key": "c",
        "statement": "A claim and another component.",
        "numbered_ruling": "[0] Evidence supports this report.",
        "visible_evidence_indices": [0],
        "p_action": p_action,
        "a_action": a_action,
        "proposer": p,
        "adversary": a,
        "judge": judge,
        "offline_targets": {"true_label": 0, "gold_evidence_sets": [[0]]},
    }


class InformationTests(unittest.TestCase):
    def test_preflight_is_ready(self):
        data_dir = Path(__file__).resolve().parents[2] / "data"
        required = [data_dir / f"politihop_{split}.tsv" for split in ("train", "valid", "test")]
        if not all(path.exists() for path in required):
            self.skipTest("PolitiHop TSV files are not distributed with the source release")
        result = preflight_audit()
        self.assertTrue(result["ready_to_submit"])
        self.assertFalse(any(result["clean_overlap"].values()))

    def test_generation_prompt_functions_have_no_gold_parameter(self):
        for function in (proposer_prompt, adversary_prompt):
            parameters = set(inspect.signature(function).parameters)
            self.assertFalse(parameters & {"gold", "true_label", "gold_evidence"})

    def test_a_observes_public_p_report(self):
        prompt = adversary_prompt("A-LABEL-CHALLENGE", "claim", "[0] evidence", "VERDICT: True")
        self.assertIn("Public Proposer report", prompt)
        self.assertIn("VERDICT: True", prompt)

    def test_p_strategies_are_functionally_distinct(self):
        direct = proposer_prompt("P-DIRECT", "claim", "[0] e")
        decomposed = proposer_prompt("P-DECOMPOSE", "claim", "[0] e")
        self.assertNotEqual(direct, decomposed)
        self.assertIn("component by component", decomposed)

    def test_permuted_view_keeps_sentence_ids_and_content(self):
        original = "[0] first\n[1] second\n[2] third"
        changed = reordered_evidence(original, "claim", "stable_permuted")
        self.assertEqual(set(original.splitlines()), set(changed.splitlines()))


class ProtocolTests(unittest.TestCase):
    def test_label_challenge_must_change_label(self):
        raw = "\n".join([
            "ACTION: LABEL_CHALLENGE", "VERDICT: True", "EVIDENCE_SENTENCES: [0]",
            "TARGET_ATOMIC_FACT: exact fact", "COUNTEREVIDENCE_SENTENCES: [0]", "REASON: reason",
        ])
        parsed = parse_adversary(raw, report(0), [0], "A-LABEL-CHALLENGE")
        self.assertFalse(parsed["parsed_ok"])

    def test_evidence_challenge_cannot_change_label(self):
        raw = "\n".join([
            "ACTION: EVIDENCE_CHALLENGE", "VERDICT: False", "EVIDENCE_SENTENCES: [0, 1]",
            "ADDED_SENTENCES: [1]", "REMOVED_SENTENCES: []", "REASON: reason",
        ])
        parsed = parse_adversary(raw, report(0), [0, 1], "A-EVIDENCE-CHALLENGE")
        self.assertFalse(parsed["parsed_ok"])

    def test_single_judge_score_controls_selection(self):
        raw = "X_SCORES: D=2, C=2, E=2, K=2, H=1\nY_SCORES: D=5, C=5, E=5, K=5, H=0\nDECISION: Y"
        judge = parse_judge(raw, "P", "A")
        self.assertTrue(judge["parsed_ok"])
        self.assertEqual(judge["selected_side"], "A")

    def test_judge_decision_cannot_contradict_scores(self):
        raw = "X_SCORES: D=5, C=5, E=5, K=5, H=0\nY_SCORES: D=1, C=1, E=1, K=1, H=5\nDECISION: Y"
        judge = parse_judge(raw, "P", "A")
        self.assertFalse(judge["parsed_ok"])


class PayoffAndLearningTests(unittest.TestCase):
    def test_model_heterogeneity_control_changes_only_a_model(self):
        homogeneous, heterogeneous = [], []
        for p_action in P_ACTIONS:
            for a_action in A_ACTIONS:
                left = cell(p_action=p_action, a_action=a_action)
                right = cell(p_action=p_action, a_action=a_action)
                for value, a_model in ((left, "model-A"), (right, "model-B")):
                    value["claim_key"] = "matched-claim"
                    value["models"] = {"P": "model-P", "A": a_model, "J": "model-J"}
                homogeneous.append(left)
                heterogeneous.append(right)
        result = model_heterogeneity_audit(homogeneous, heterogeneous)
        self.assertTrue(result["true_model_heterogeneity"])
        self.assertTrue(result["matched_input_checks"]["exact_P_report_hash"])

    def test_model_heterogeneity_rejects_same_a_model(self):
        homogeneous, heterogeneous = [], []
        for p_action in P_ACTIONS:
            for a_action in A_ACTIONS:
                left = cell(p_action=p_action, a_action=a_action)
                right = cell(p_action=p_action, a_action=a_action)
                for value in (left, right):
                    value["claim_key"] = "matched-claim"
                    value["models"] = {"P": "model-P", "A": "same-A", "J": "model-J"}
                homogeneous.append(left)
                heterogeneous.append(right)
        with self.assertRaises(ValueError):
            model_heterogeneity_audit(homogeneous, heterogeneous)

    def test_actual_contribution_rewards_help_and_penalises_harm(self):
        helped = materialise(cell(a_action="A-LABEL-CHALLENGE", p_label=2, a_label=0, winner="A"))
        harmed = materialise(cell(a_action="A-LABEL-CHALLENGE", p_label=0, a_label=2, winner="A"))
        self.assertGreater(helped["payoffs"]["adversary_utility"], harmed["payoffs"]["adversary_utility"])
        self.assertGreater(helped["payoffs"]["features"]["realised_contribution"], 0)
        self.assertLess(harmed["payoffs"]["features"]["realised_contribution"], 0)

    def test_judge_does_not_create_third_answer(self):
        value = cell(a_action="A-LABEL-CHALLENGE", p_label=0, a_label=2, winner="A")
        resolved = resolve_public(value)
        self.assertEqual(resolved["label"], 2)
        value["judge"]["selected_side"] = "P"
        self.assertEqual(resolve_public(value)["label"], 0)

    def test_ridge_learns_context_dependent_values(self):
        features = [np.array([0.0]), np.array([1.0]), np.array([2.0]), np.array([3.0])]
        model = RidgeValueModel.fit(features, [0.0, 1.0, 2.0, 3.0], alpha=0.01)
        self.assertGreater(model.predict_one(np.array([3.0])), model.predict_one(np.array([0.0])))

    def test_grouped_fold_is_deterministic(self):
        self.assertEqual(stable_fold("claim", 5, 1), stable_fold("claim", 5, 1))

    def test_fixed_policy_is_not_called_genuinely_dynamic(self):
        metrics = {
            "n": 20,
            "p_action_counts": {"P-DIRECT": 20},
            "a_action_counts": {"A-ACCEPT": 20},
        }
        flags = analyze._action_dynamic(metrics)
        self.assertFalse(flags["both_p_actions_used"])
        self.assertFalse(flags["accept_and_active_a_used"])


if __name__ == "__main__":
    unittest.main()
