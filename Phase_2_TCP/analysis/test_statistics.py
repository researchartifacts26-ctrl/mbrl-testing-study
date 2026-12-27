"""Checks for pairing, unavailable values, and exact-test resolution."""

import unittest

import numpy as np
import pandas as pd

from . import paired_signflip, crafter_statistics, frameworks
from .statistics import normalise, check_pairs, paired_tables, mask_unavailable_metrics, describe


class StatisticalChecks(unittest.TestCase):
    def test_exact_resolution(self):
        for n in [7, 10]:
            differences = np.ones(n)
            expected = 2 / 2**n
            self.assertEqual(paired_signflip.sign_flip_p(differences, "check")[0], expected)
            self.assertEqual(crafter_statistics.exact_paired_p(differences), expected)
            self.assertEqual(frameworks.exact_two_sided(differences), expected)

    def test_zero_differences(self):
        result = paired_signflip.paired_summary(np.ones(10), np.ones(10), "zero")
        self.assertEqual(result["p_raw"], 1)
        self.assertEqual(result["rank_biserial"], 0)
        self.assertEqual((result["ci95_low"], result["ci95_high"]), (0, 0))

    def test_holm_family(self):
        values = [.015625, .015625, .6]
        expected = [.046875, .046875, .6]
        for adjust in [paired_signflip.holm, crafter_statistics.holm, frameworks.holm]:
            np.testing.assert_allclose(adjust(values), expected, rtol=0, atol=0)

    def make_frame(self):
        rows = []
        for run in range(6):
            for method, value in [("FIFO", .5), ("Random", .51), ("Signal", .7)]:
                rows.append({"run_id": run, "TCP": method, "APFD": value, "FR": .2})
        return normalise(pd.DataFrame(rows), "Example", "Phase1")

    def test_unmatched_runs(self):
        frame = self.make_frame()
        frame = frame.loc[~(frame.run_id.eq("0") & frame.TCP.eq("Signal"))]
        with self.assertRaisesRegex(ValueError, "incomplete method set"):
            check_pairs(frame)

    def test_unavailable_is_not_zero(self):
        frame = self.make_frame()
        frame.loc[frame.run_id.eq("0") & frame.TCP.eq("Signal"), "APFD"] = np.nan
        base, _ = paired_tables(frame, "unavailable")
        fifo = base.loc[base.reference.eq("FIFO")].set_index("TCP")
        self.assertTrue(np.isnan(fifo.loc["Signal", "p_raw"]))
        self.assertTrue(np.isnan(fifo.loc["Signal", "p_holm"]))
        self.assertEqual(fifo.loc["Random", "family_size"], 2)
        self.assertEqual(fifo.loc["Random", "p_holm"], .0625)

    def test_duplicate_observations(self):
        frame = self.make_frame()
        with self.assertRaisesRegex(ValueError, "Duplicate setting/run/method"):
            normalise(pd.concat([frame, frame.iloc[:1]]), "Example", "Phase1")

    def test_conflicting_aliases(self):
        frame = self.make_frame()
        frame["n_failures"], frame["Failures"] = 2, 3
        with self.assertRaisesRegex(ValueError, "Conflicting columns"):
            normalise(frame, "Example", "Phase1")

    def test_cached_timing_availability(self):
        frame = self.make_frame()
        frame["TCP_time"] = 0.0
        self.assertTrue(describe(frame).query("metric == 'TCP_time'")["mean"].eq(0).all())
        masked = mask_unavailable_metrics(frame, {"TCP_time": "cached_order_recalculation"})
        summary = describe(masked).query("metric == 'TCP_time'")
        self.assertTrue(summary["mean"].isna().all())
        self.assertTrue(summary.n_available.eq(0).all())
        self.assertTrue(summary.availability.eq("unavailable").all())
        self.assertTrue(summary.availability_reason.eq("cached_order_recalculation").all())
        self.assertTrue(frame.TCP_time.eq(0).all())


if __name__ == "__main__":
    unittest.main()
