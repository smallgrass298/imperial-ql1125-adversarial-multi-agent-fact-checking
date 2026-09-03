import json
import math
import unittest

from game_theory_experiments_v13_bonded_paj.confidence import (
    HIGH_BOND,
    LOW_BOND,
    apply_bond_policy,
    binary_calibration_metrics,
    bond_expected_utilities,
    choose_bond,
    fit_bond_policy,
    fit_temperature_grid,
    grouped_oof_calibration,
    p_label_probability,
    softmax,
    stable_group_folds,
)


def row(key, scores, p_label, gold_label):
    return {
        "claim_key": key,
        "normalized_log_scores": scores,
        "p_label": p_label,
        "gold_label": gold_label,
    }


class TestConfidenceMath(unittest.TestCase):
    def test_softmax_is_stable_and_temperature_changes_sharpness(self):
        cold = softmax([1000.0, 999.0, 998.0], temperature=0.5)
        warm = softmax([1000.0, 999.0, 998.0], temperature=2.0)
        self.assertAlmostEqual(sum(cold), 1.0)
        self.assertAlmostEqual(sum(warm), 1.0)
        self.assertGreater(cold[0], warm[0])
        self.assertTrue(all(math.isfinite(value) for value in cold + warm))

    def test_q_is_probability_of_actual_p_label_not_argmax(self):
        scores = [4.0, 3.0, 0.0]
        probabilities = softmax(scores, 1.0)
        self.assertAlmostEqual(
            p_label_probability(scores, p_label=1, temperature=1.0),
            probabilities[1],
        )
        self.assertNotEqual(probabilities.index(max(probabilities)), 1)

    def test_bond_expected_utility_and_low_tie_break(self):
        threshold = 5.0 / 6.0
        utilities = bond_expected_utilities(threshold)
        self.assertAlmostEqual(utilities[HIGH_BOND], utilities[LOW_BOND])
        self.assertEqual(choose_bond(threshold), LOW_BOND)
        self.assertEqual(choose_bond(0.90), HIGH_BOND)
        self.assertEqual(choose_bond(0.70), LOW_BOND)

    def test_binary_metrics_report_required_values(self):
        metrics = binary_calibration_metrics([0.8, 0.2], [1, 0], n_bins=5)
        self.assertAlmostEqual(metrics["brier"], 0.04)
        self.assertAlmostEqual(metrics["ece"], 0.2)
        self.assertGreater(metrics["nll"], 0.0)


class TestTrainOnlyCalibration(unittest.TestCase):
    def test_temperature_grid_selects_declared_candidate(self):
        # Very sharp identical logits cannot admit that some P labels are wrong;
        # a warmer scalar temperature therefore has lower multiclass NLL.
        rows = [
            row(f"k-{index}", [5.0, 0.0, 0.0], 0, 0 if index < 6 else 1)
            for index in range(12)
        ]
        fit = fit_temperature_grid(rows, temperature_grid=[0.5, 1.0, 4.0])
        self.assertEqual(fit["temperature"], 4.0)
        self.assertEqual(len(fit["grid"]), 3)

    def test_grouped_folds_are_stable_and_keep_duplicates_together(self):
        keys = ["same", "x", "same", "y", "z", "w"]
        first = stable_group_folds(keys, n_folds=3, seed=19)
        second = stable_group_folds(reversed(keys), n_folds=3, seed=19)
        self.assertEqual(first, second)
        self.assertIn("same", first)
        self.assertEqual(set(first.values()), {0, 1, 2})

    def test_grouped_oof_uses_training_fold_constant(self):
        rows = []
        for index in range(15):
            # Repeated rows for a claim must receive the same held-out fold.
            gold = 0 if index % 3 == 0 else 1
            rows.append(row(f"claim-{index}", [0.0, 0.0, 0.0], 0, gold))
            rows.append(row(f"claim-{index}", [0.0, 0.0, 0.0], 0, gold))
        result = grouped_oof_calibration(
            rows, n_folds=5, temperature_grid=[1.0], seed=5
        )
        folds_by_key = {}
        for prediction in result["predictions"]:
            folds_by_key.setdefault(prediction["claim_key"], set()).add(
                prediction["fold"]
            )
        self.assertTrue(all(len(folds) == 1 for folds in folds_by_key.values()))
        self.assertEqual(result["n"], len(rows))
        self.assertIn("brier", result["calibrated"])
        self.assertIn("ece", result["calibrated"])
        self.assertIn("nll", result["constant_baseline"])

    def test_uninformative_calibration_falls_back_to_all_low(self):
        # Construct exactly one correct P per three keys inside every stable
        # fold, so uniform q=1/3 is identical to the train-fold constant.
        keys = [f"claim-{index}" for index in range(15)]
        fold_map = stable_group_folds(keys, n_folds=5, seed=23)
        by_fold = {}
        for key, fold in fold_map.items():
            by_fold.setdefault(fold, []).append(key)
        rows = []
        for keys_in_fold in by_fold.values():
            for position, key in enumerate(sorted(keys_in_fold)):
                rows.append(row(key, [0.0, 0.0, 0.0], 0, 0 if position == 0 else 1))
        policy = fit_bond_policy(
            rows,
            n_folds=5,
            seed=23,
            temperature_grid=[1.0],
        )
        self.assertFalse(policy["calibration_safe_for_high_bond"])
        self.assertTrue(policy["fallback_all_low"])
        decision = apply_bond_policy([20.0, 0.0, 0.0], 0, policy)
        self.assertEqual(decision["utility_maximising_bond"], HIGH_BOND)
        self.assertEqual(decision["bond"], LOW_BOND)
        json.dumps(policy)  # all policy artifacts must be JSON serialisable


if __name__ == "__main__":
    unittest.main()
