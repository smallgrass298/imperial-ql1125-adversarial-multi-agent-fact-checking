import unittest

from game_theory_experiments_v11_3_grounded_disagreement_game.fit_correction_gate import (
    apply_gate,
    examples,
    features,
    oof_predictions,
)
from game_theory_experiments_v6_1.learning import fit_action_value_cv
from game_theory_experiments_v11_independent_debate.fit_game import (
    evaluate,
    fit_models,
    fixed_pair,
    groups,
    oof_predictions as game_oof_predictions,
)
from game_theory_experiments_v11_3_grounded_disagreement_game.fit_conservative_game import (
    select_train_margin,
)
from game_theory_experiments_v11_3_grounded_disagreement_game.oracle_audit import oracle_summary
from game_theory_experiments_v11_3_grounded_disagreement_game.protocol import (
    materialise_v113,
    parse_arbiter,
    parse_challenge,
    parse_defense,
    resolution,
)


def role(label, evidence):
    return {
        "label": label, "evidence": evidence, "parsed_ok": True,
        "citations_valid": True, "prompt_tokens": 0,
        "generated_tokens": 0, "latency_s": 0.0,
        "challenge_status": "POTENTIAL_CHALLENGE",
    }


def source(p_label=0, a_label=1, true_label=1):
    return {
        "schema_version": "11.2-original-side-disagreement-arbitration",
        "rollout_id": "v11.2:train:0:P-DECOMPOSE:A-FALSIFY",
        "source_rollout_id": "v11:train:0:P-DECOMPOSE:A-FALSIFY",
        "split": "train", "index": 0, "claim_key": "claim",
        "statement": "Alpha and beta are true.",
        "numbered_ruling": "1. Alpha is true.\n2. Beta is false.",
        "visible_evidence_indices": [1, 2],
        "true_label": true_label, "gold_evidence_sets": [[2]],
        "p_action": "P-DECOMPOSE", "a_action": "A-FALSIFY",
        "scout": {
            "parsed_ok": True, "component_count": 2, "hop_type": "ONE",
            "boundary_risk": "HIGH", "contradiction_risk": "HIGH",
            "temporal_numeric_risk": "LOW",
            "p_strategy_prior": "P-DECOMPOSE",
            "a_strategy_prior": "A-FALSIFY", "reason": "two parts",
        },
        "proposer": role(p_label, [1]), "adversary": role(a_label, [2]),
        "rebuttal": {**role(a_label, [2]), "decision": "REVISE"},
        "judge": {},
    }


def packets_and_passes():
    defense = parse_defense(
        "SUPPORTED_COMPONENT: alpha\nSUPPORT_EVIDENCE: [1]\n"
        "CRITIQUE_OF_A: weak\nUNCERTAINTY: LOW\nREASON: one", [1, 2]
    )
    challenge = parse_challenge(
        "TARGET_COMPONENT: beta\nERROR_TYPE: CONTRADICTION\n"
        "CONTRADICTING_EVIDENCE: [2]\nCHANGE_JUSTIFIED: YES\nREASON: two", [1, 2]
    )
    first = parse_arbiter(
        "X_LABEL_SCORE: 1\nY_LABEL_SCORE: 5\nALTERNATIVE_CORRECTION: YES\n"
        "WINNER: Y\nCONFIDENCE: 5\nREASON: y wins", "P", "A"
    )
    second = parse_arbiter(
        "X_LABEL_SCORE: 5\nY_LABEL_SCORE: 1\nALTERNATIVE_CORRECTION: YES\n"
        "WINNER: X\nCONFIDENCE: 4\nREASON: x wins", "A", "P"
    )
    return defense, challenge, [first, second]


class TestGroundedProtocol(unittest.TestCase):
    def test_defense_contains_no_decision_label(self):
        defense, _, _ = packets_and_passes()
        self.assertTrue(defense["parsed_ok"])
        self.assertNotIn("label", defense)
        self.assertNotIn("decision", defense)

    def test_yes_challenge_requires_visible_evidence(self):
        challenge = parse_challenge(
            "TARGET_COMPONENT: beta\nERROR_TYPE: CONTRADICTION\n"
            "CONTRADICTING_EVIDENCE: []\nCHANGE_JUSTIFIED: YES\nREASON: none", [1, 2]
        )
        self.assertFalse(challenge["parsed_ok"])

    def test_a_requires_two_order_consensus_and_certificate(self):
        defense, challenge, passes = packets_and_passes()
        self.assertEqual(resolution(defense, challenge, passes)["consensus_candidate"], "A")
        passes[1]["alternative_correction"] = "NO"
        self.assertEqual(resolution(defense, challenge, passes)["consensus_candidate"], "P")

    def test_old_rebuttal_cannot_replace_original_p(self):
        defense, challenge, passes = packets_and_passes()
        output = materialise_v113(source(), defense, challenge, passes, winner="P")
        self.assertEqual(output["outcome"]["final"]["label"], 0)
        self.assertIsNone(output["rebuttal"])
        self.assertTrue(output["outcome"]["events"]["old_rebuttal_removed"])

    def test_value_gate_requires_positive_a_advantage(self):
        defense, challenge, passes = packets_and_passes()
        raw = materialise_v113(source(), defense, challenge, passes)
        keep = apply_gate(raw, {"P": 1.0, "A": 0.9})
        change = apply_gate(raw, {"P": 0.9, "A": 1.0})
        self.assertEqual(keep["outcome"]["final"]["label_source"], "P")
        self.assertEqual(change["outcome"]["final"]["label_source"], "A")

    def test_inference_features_do_not_use_gold(self):
        defense, challenge, passes = packets_and_passes()
        first = materialise_v113(source(true_label=0), defense, challenge, passes)
        second_source = source(true_label=2)
        second_source["gold_evidence_sets"] = [[1, 2]]
        second = materialise_v113(second_source, defense, challenge, passes)
        self.assertEqual(features(first), features(second))


class TestOracleAudit(unittest.TestCase):
    def test_oracle_gain_detects_claim_specific_best_cells(self):
        rows = []
        actions = (
            "P-DECOMPOSE|A-FALSIFY", "P-DECOMPOSE|A-BOUNDARY",
            "P-CHAIN|A-FALSIFY", "P-CHAIN|A-BOUNDARY",
        )
        for index in (0, 1):
            for position, action in enumerate(actions):
                p_action, a_action = action.split("|")
                value = 2.0 if position == index else 0.0
                rows.append({
                    "index": index, "p_action": p_action, "a_action": a_action,
                    "payoffs": {"joint_utility": value, "p_local": value, "a_local": value},
                })
        result = oracle_summary(rows, "full_joint")
        self.assertGreater(result["oracle_gain_over_fixed"], 0.0)
        self.assertEqual(result["claims_with_positive_oracle_gain_over_fixed"], 1)


class TestGroupedCorrectionModel(unittest.TestCase):
    def synthetic_rows(self):
        rows = []
        p_actions = ("P-DECOMPOSE", "P-CHAIN")
        a_actions = ("A-FALSIFY", "A-BOUNDARY")
        defense, challenge, passes = packets_and_passes()
        for index in range(10):
            for p_action in p_actions:
                for a_action in a_actions:
                    value = source(true_label=index % 2)
                    value["index"] = index
                    value["p_action"] = p_action
                    value["a_action"] = a_action
                    value["rollout_id"] = f"v11.2:train:{index}:{p_action}:{a_action}"
                    rows.append(materialise_v113(value, defense, challenge, passes))
        return rows

    def test_every_disagreement_receives_an_oof_prediction(self):
        rows = self.synthetic_rows()
        training = examples(rows)
        feature_names = tuple(sorted(training[0]["features"]))
        model = fit_action_value_cv(
            training, ("P", "A"), feature_names, (1.0, 10.0), folds=5,
        )
        predictions = oof_predictions(rows, model.alpha)
        self.assertEqual(len(predictions), len(rows))
        self.assertTrue(all(set(value) == {"P", "A"} for value in predictions.values()))

    def test_conservative_qre_fit_accepts_gated_factorial_rows(self):
        rows = self.synthetic_rows()
        training = examples(rows)
        feature_names = tuple(sorted(training[0]["features"]))
        gate_model = fit_action_value_cv(
            training, ("P", "A"), feature_names, (1.0, 10.0), folds=5,
        )
        gate_predictions = oof_predictions(rows, gate_model.alpha)
        gated = [apply_gate(row, gate_predictions[row["rollout_id"]]) for row in rows]
        game = groups(gated)
        models = fit_models(game)
        predictions = game_oof_predictions(game, models)
        fixed_action, _, fixed_rows = fixed_pair(game, game)
        selected, audit = select_train_margin(
            game, predictions, fixed_action, evaluate(fixed_rows)
        )
        self.assertEqual(len(selected["rows"]), 10)
        self.assertTrue(audit)


if __name__ == "__main__":
    unittest.main()
