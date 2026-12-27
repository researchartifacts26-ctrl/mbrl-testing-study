from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from scipy import stats

from refit_native_scores import INPUT_SHA256, comparison, native_refit, recompute, score_vectors


class NativeScoreRefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = Path(__file__).with_name("FROZEN_NATIVE_SCORE_VECTORS.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == INPUT_SHA256
        cls.data = json.loads(raw)
        cls.result = recompute(cls.data)

    def test_exact_coverage_and_agreement(self):
        s = self.result["summary"]
        self.assertEqual(s["first_order_tests_refit"], 80)
        self.assertEqual(s["tests_matching_saved"], 80)
        self.assertEqual(s["native_kill_matches"], 80)
        self.assertEqual(s["tests_with_mismatch"], 0)
        self.assertEqual(s["first_order_refits_held"], 10)
        self.assertEqual(s["boundary_search_refits_held"], 28)

    def test_no_origin_imputation(self):
        rows = self.result["refitted_first_order_tests"]
        self.assertTrue(all(r["environment"] != {"l": 1., "m": 1.} for r in rows))
        self.assertEqual(len(self.result["held_refits"]), 38)
        self.assertFalse(self.result["original_native_decisions_replaced"])

    def test_independent_regression_design_recheck(self):
        # Independent OLS design-matrix implementation of the Gaussian binary
        # predictor. Source uses the normal tail, not the finite-df t tail.
        for row in self.result["refitted_first_order_tests"]:
            x, y = np.array(row["original_score_vector"]), np.array(row["mutant_score_vector"])
            response = np.r_[x, y]
            design = np.c_[np.ones(20), np.r_[np.zeros(10), np.ones(10)]]
            beta = np.linalg.solve(design.T @ design, design.T @ response)
            residual = response-design @ beta
            variance = residual @ residual/18
            covariance = variance*np.linalg.inv(design.T @ design)
            z = beta[1]/np.sqrt(covariance[1, 1])
            self.assertAlmostEqual(z, row["refit"]["source_gaussian_glm_statistic"], places=10)
            # Log tails remain finite when exp(log_p) underflows.
            self.assertTrue(np.isfinite(np.log(2)+stats.norm.logsf(abs(z))))

    def test_zero_variance_not_forced_to_decision(self):
        with self.assertRaises(ValueError):
            native_refit([1.]*10, [2.]*10)

    def test_small_positive_p_not_equal_to_underflow_zero(self):
        self.assertTrue(comparison({"p_value": 0.}, {"p_value": 1e-320}))

    def test_duplicate_episode_rejected(self):
        d = deepcopy(self.data)
        rr = d["score_suites"][0]["episodes"]
        rr[1]["episode_id"] = rr[0]["episode_id"]
        with self.assertRaises(ValueError):
            score_vectors(d)

    def test_configuration_hash_mismatch_rejected(self):
        d = deepcopy(self.data)
        d["score_suites"][0]["configuration"] = "fabricated"
        with self.assertRaises(ValueError):
            score_vectors(d)

    def test_unmatched_start_order_rejected(self):
        d = deepcopy(self.data)
        d["score_suites"][0]["episodes"][0]["start_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            score_vectors(d)


if __name__ == "__main__":
    unittest.main()
