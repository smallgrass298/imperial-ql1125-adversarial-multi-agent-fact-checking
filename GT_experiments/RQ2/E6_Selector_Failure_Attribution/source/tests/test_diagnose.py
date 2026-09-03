from __future__ import annotations

import unittest

from game_theory_experiments_v15_2_selector_diagnosis.diagnose import _auc, _pearson


class DiagnosticMathTests(unittest.TestCase):
    def test_auc_orders_positive_above_negative(self):
        self.assertEqual(_auc([2.0, 3.0], [0.0, 1.0]), 1.0)
        self.assertEqual(_auc([0.0], [1.0]), 0.0)
        self.assertEqual(_auc([1.0], [1.0]), 0.5)

    def test_pearson(self):
        self.assertAlmostEqual(_pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(_pearson([1, 2, 3], [6, 4, 2]), -1.0)


if __name__ == "__main__":
    unittest.main()

