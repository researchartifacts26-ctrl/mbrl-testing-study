"""Synthetic tests, not experimental observations; no source code execution."""
from fractions import Fraction as F
import itertools
import math
import unittest

import numpy as np

import close_statistics as cs


class StatisticsTests(unittest.TestCase):
    def test_all_ties_are_non_significant(self):
        x = {s: [F(1)] * 5 for s in cs.SOURCES}
        actual = cs.exact_stratified_label_test(x, x)
        self.assertEqual(actual["assignments_evaluated"], 63504)
        self.assertEqual(actual["extreme_assignments"], 63504)
        self.assertEqual(actual["exact_two_sided_p"], 1.0)
        self.assertEqual(actual["mean_difference_percentage_points"], 0.0)

    def test_complete_separation_minimum_p(self):
        x = {s: [F(1)] * 5 for s in cs.SOURCES}
        y = {s: [F(0)] * 5 for s in cs.SOURCES}
        actual = cs.exact_stratified_label_test(x, y)
        self.assertEqual(actual["extreme_assignments"], 2)
        self.assertEqual(F(actual["p_exact_numerator"], actual["p_exact_denominator"]), F(2, 63504))
        self.assertEqual(actual["mean_difference_percentage_points"], 100.0)

    def test_bruteforce_fraction_ties_and_source_constraints(self):
        x = {"A": [F(1, 499), F(240, 500)], "B": [F(100, 499), F(80, 500)]}
        y = {"A": [F(0), F(300, 500)], "B": [F(20, 499), F(150, 500)]}
        actual = cs.exact_stratified_label_test(x, y)
        pools = [x[s] + y[s] for s in cs.SOURCES]
        observed = abs(sum((sum(x[s]) - sum(y[s])) for s in cs.SOURCES) / 4)
        statistics = []
        for a, b in itertools.product(list(itertools.combinations(range(4), 2)), repeat=2):
            chosen = sum(pools[0][i] for i in a) + sum(pools[1][i] for i in b)
            statistics.append(abs((2 * chosen - sum(pools[0]) - sum(pools[1])) / 4))
        expected = F(sum(v >= observed for v in statistics), len(statistics))
        self.assertEqual(actual["assignments_evaluated"], 36)
        self.assertEqual(F(actual["p_exact_numerator"], actual["p_exact_denominator"]), expected)

    def test_method_and_source_swaps(self):
        x = {"A": [F(i, 500) for i in range(5)], "B": [F(i, 499) for i in range(40, 45)]}
        y = {"A": [F(i, 500) for i in range(2, 7)], "B": [F(i, 499) for i in range(32, 37)]}
        first, swapped = cs.exact_stratified_label_test(x, y), cs.exact_stratified_label_test(y, x)
        self.assertEqual(first["exact_two_sided_p"], swapped["exact_two_sided_p"])
        self.assertEqual(first["statistic_scaled_integer"], -swapped["statistic_scaled_integer"])
        by_source = cs.exact_stratified_label_test({"A": x["B"], "B": x["A"]}, {"A": y["B"], "B": y["A"]})
        self.assertEqual(first["exact_two_sided_p"], by_source["exact_two_sided_p"])

    def test_holm_retains_held_slots_without_observed_p(self):
        rows = [{"status": "COMPUTED_POSTHOC_SOURCE_STRATIFIED", "p_exact_numerator": 1,
                 "p_exact_denominator": 31752},
                {"status": "COMPUTED_POSTHOC_SOURCE_STRATIFIED", "p_exact_numerator": 1,
                 "p_exact_denominator": 100},
                *[{"status": "HELD", "exact_two_sided_p": None, "holm_adjusted_p": None} for _ in range(340)]]
        cs.holm_adjust(rows)
        self.assertEqual(F(rows[0]["holm_adjusted_exact_numerator"], rows[0]["holm_adjusted_exact_denominator"]), F(342, 31752))
        self.assertEqual(rows[1]["holm_adjusted_p"], 1)
        self.assertTrue(all(r["holm_adjusted_p"] is None for r in rows[2:]))

    def test_bootstrap_is_deterministic_and_not_paired(self):
        x = {"A": [F(i, 500) for i in range(5)], "B": [F(i, 499) for i in range(40, 45)]}
        y = {"A": [F(i, 500) for i in range(2, 7)], "B": [F(i, 499) for i in range(32, 37)]}
        a = cs.bootstrap_contrast(x, y, "synthetic", resamples=1000)
        b = cs.bootstrap_contrast(x, y, "synthetic", resamples=1000)
        self.assertEqual(a, b)
        self.assertLess(a["mean_difference_percentage_points_ci95_low"], a["mean_difference_percentage_points_ci95_high"])

    def test_degenerate_intervals_withheld(self):
        x = {s: [F(1)] * 5 for s in cs.SOURCES}
        out = cs.bootstrap_group(x, "syntheticdegenerate", resamples=100)
        self.assertIsNone(out["mean_FR_percent_ci95_low"])
        self.assertEqual(out["mean_FR_percent_empirical_bootstrap_low"], 100)
        pair = cs.bootstrap_contrast(x, x, "syntheticdegeneratepair", resamples=100)
        self.assertIsNone(pair["mean_difference_percentage_points_ci95_low"])
        self.assertIsNone(pair["cliffs_delta_balanced_mixture_ci95_low"])

    def test_unbalanced_design_rejected(self):
        with self.assertRaises(ValueError):
            cs.exact_stratified_label_test({"A": [F(0)], "B": [F(1)]},
                                           {"A": [F(0), F(1)], "B": [F(1)]})

    def test_cliff_ties_count_zero(self):
        self.assertEqual(cs.cliffs_delta([0, 1], [0, 1]), 0)
        self.assertEqual(cs.cliffs_delta([2, 2], [0, 1]), 1)
        self.assertEqual(cs.cliffs_delta([0, 1], [2, 2]), -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
