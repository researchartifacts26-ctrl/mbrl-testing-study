"""Synthetic and provenance-only tests for source/runtime overlap inference."""
from copy import deepcopy
from fractions import Fraction as F
import itertools
import json
from pathlib import Path
import unittest

import close_runtime_overlap as hw
import close_statistics as cs


def brute_fraction_test(strata):
    information = [F(len(x) * len(y), len(x) + len(y)) for x, y in strata]
    weights = [v / sum(information) for v in information]
    observed = sum(w * (sum(x) / len(x) - sum(y) / len(y)) for w, (x, y) in zip(weights, strata))
    options = []
    for x, y in strata:
        pooled = x + y
        options.append([(sum(pooled[i] for i in ids) / len(x) -
                         sum(pooled[i] for i in range(len(pooled)) if i not in ids) / len(y))
                        for ids in itertools.combinations(range(len(pooled)), len(x))])
    null = [sum(w * v for w, v in zip(weights, values)) for values in itertools.product(*options)]
    return observed, F(sum(abs(value) >= abs(observed) for value in null), len(null)), len(null)


class RuntimeOverlapTests(unittest.TestCase):
    def test_unequal_cells_match_fraction_bruteforce(self):
        strata = [([F(0), F(1, 500)], [F(3, 499)]),
                  ([F(40, 500)], [F(300, 499), F(31, 500)])]
        effect, expected, allocations = brute_fraction_test(strata)
        actual = hw.exact_overlap_test(strata)
        self.assertEqual(F(actual["p_exact_numerator"], actual["p_exact_denominator"]), expected)
        self.assertEqual(F(actual["overlap_effect_exact_numerator"], actual["overlap_effect_exact_denominator"]), effect)
        self.assertEqual(actual["assignments_evaluated"], allocations)

    def test_nonzero_raw_hardware_mix_is_not_effect(self):
        # Each shared hardware stratum has equal outcomes; imbalance alone must
        # not become a framework effect despite nonzero pooled raw differences.
        strata = [([F(0), F(0)], [F(0)]), ([F(1)], [F(1), F(1)])]
        result = hw.exact_overlap_test(strata)
        self.assertEqual(result["overlap_FR_difference_percentage_points"], 0)
        self.assertEqual(result["exact_two_sided_p"], 1)

    def test_group_swap_and_hardware_location_invariance(self):
        strata = [([F(1), F(3)], [F(2)]), ([F(4)], [F(2), F(0)])]
        first = hw.exact_overlap_test(strata)
        reversed_groups = hw.exact_overlap_test([(y, x) for x, y in strata])
        shifted = hw.exact_overlap_test([([v + i * 100 for v in x], [v + i * 100 for v in y])
                                         for i, (x, y) in enumerate(strata)])
        self.assertEqual(first["exact_two_sided_p"], reversed_groups["exact_two_sided_p"])
        self.assertEqual(first["exact_two_sided_p"], shifted["exact_two_sided_p"])
        self.assertEqual(first["overlap_FR_difference_percentage_points"], -reversed_groups["overlap_FR_difference_percentage_points"])
        self.assertEqual(first["overlap_FR_difference_percentage_points"], shifted["overlap_FR_difference_percentage_points"])

    def test_singletons_no_ci(self):
        result = hw.overlap_bootstrap([([F(0)], [F(1), F(1)])], "synthetic")
        self.assertEqual(result["effect_ci_status"], "WITHHELD_SINGLETON_WEIGHTED_CELL")
        self.assertEqual(result["bootstrap_resamples"], 0)
        self.assertIsNone(result["effect_ci95_low_pp"])

    def test_bootstrap_reproducible_and_degeneracy_held(self):
        sample = [([F(0), F(2)], [F(1), F(3)])]
        self.assertEqual(hw.overlap_bootstrap(sample, "test"), hw.overlap_bootstrap(sample, "test"))
        constant = hw.overlap_bootstrap([([F(1), F(1)], [F(1), F(1)])], "constant")
        self.assertEqual(constant["effect_ci_status"], "WITHHELD_DEGENERATE_EMPIRICAL_DISTRIBUTION")

    def test_asymmetric_test_does_not_double_small_tail(self):
        sample = [([F(0)], [F(1), F(1)])]
        result = hw.exact_overlap_test(sample)
        # Label-allocation statistics are -1,+1/2,+1/2; absolute convention =1/3.
        self.assertEqual(F(result["p_exact_numerator"], result["p_exact_denominator"]), F(1, 3))

    def test_provenance_plan_not_outcome_dependent(self):
        path = Path(__file__).resolve().parent / "FROZEN_STATISTICAL_INPUTS.json"
        data, fingerprint = cs.read_json(path)
        groups = hw.validate_input(data, fingerprint)
        plan = hw.make_plan(data, groups)
        modified = deepcopy(data)
        for r in modified["candidate_runs"]:
            r["failures"] = r["primary_eligible_episodes"] - r["failures"]
            r["common_failure_rate"] = 1 - r["common_failure_rate"]
        from collections import defaultdict
        changed_groups = defaultdict(list)
        for r in modified["candidate_runs"]:
            changed_groups[(r["condition"], r["framework"])].append(r)
        self.assertEqual(plan, hw.make_plan(modified, changed_groups))
        self.assertEqual(len(plan["plans"]), 342)
        self.assertEqual(sum(p["status"] == "ELIGIBLE_SOURCE_RUNTIME_OVERLAP" for p in plan["plans"]), 105)
        mixed_ids = {r["store_id"] for r in data["candidate_runs"] if r["hardware"]["mixed_session_hardware"]}
        self.assertEqual(len(mixed_ids), 11)
        retained = {sid for p in plan["plans"] for key in ("retained_left_store_ids", "retained_right_store_ids") for sid in p[key]}
        self.assertFalse(mixed_ids & retained)


if __name__ == "__main__":
    unittest.main(verbosity=2)
