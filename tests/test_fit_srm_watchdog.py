"""Unit tests for fit_srm_watchdog."""

from __future__ import annotations

import math
import unittest

from tailor_fit_ab.fit_srm_watchdog.contracts import (
    SrmBucketObservation,
    SrmValidationError,
)
from tailor_fit_ab.fit_srm_watchdog.service import (
    FitSrmWatchdog,
    chi_square_survival_pvalue,
    welford_reduce,
)


class TestFitSrmWatchdog(unittest.TestCase):
    def setUp(self) -> None:
        self.watchdog = FitSrmWatchdog(default_alpha=0.001, default_eps=1e-12)

    def test_srm_balanced_passes(self) -> None:
        verdict = self.watchdog.evaluate_srm(
            [
                SrmBucketObservation("control", 4980, 0.5),
                SrmBucketObservation("treatment", 5020, 0.5),
            ]
        )
        self.assertFalse(verdict.is_srm_alert)
        self.assertEqual(verdict.status_code, "SRM_BALANCED")
        self.assertGreater(verdict.p_value, 0.05)

    def test_srm_skewed_triggers_alert(self) -> None:
        verdict = self.watchdog.evaluate_srm(
            [
                SrmBucketObservation("control", 5840, 0.5),
                SrmBucketObservation("treatment", 4160, 0.5),
            ]
        )
        self.assertTrue(verdict.is_srm_alert)
        self.assertEqual(verdict.status_code, "SRM_MISMATCH_ALERT")
        self.assertLess(verdict.p_value, 0.001)

    def test_multibucket_chi_square_pvalue_bounds(self) -> None:
        p_small = chi_square_survival_pvalue(18.0, dof=2)
        p_zero = chi_square_survival_pvalue(0.0, dof=3)
        self.assertLess(p_small, 0.001)
        self.assertEqual(p_zero, 1.0)

    def test_welford_large_offset_and_zero_variance(self) -> None:
        offset_series = [100000.041, 100000.043, 100000.039, 100000.045, 100000.042, 100000.040]
        summary = self.watchdog.summarize_telemetry(
            "offset_1e5",
            offset_series,
            baseline_target=100000.040,
        )
        self.assertGreaterEqual(summary.variance, 0.0)
        self.assertFalse(math.isnan(summary.std_dev))
        self.assertFalse(math.isnan(summary.z_norm))
        self.assertAlmostEqual(summary.mean, 100000.04166666667, places=6)

        const_series = [100000.05, 100000.05, 100000.05, 100000.05]
        zero_summary = self.watchdog.summarize_telemetry(
            "const_zero_var",
            const_series,
            baseline_target=100000.05,
        )
        self.assertTrue(zero_summary.zero_variance_guarded)
        self.assertEqual(zero_summary.variance, 0.0)
        self.assertEqual(zero_summary.status_code, "TELEMETRY_ZERO_VAR_GUARDED")
        self.assertTrue(math.isfinite(zero_summary.z_norm))

    def test_empty_telemetry_and_empty_traffic_safe(self) -> None:
        empty_srm = self.watchdog.evaluate_srm(
            [
                SrmBucketObservation("control", 0, 0.5),
                SrmBucketObservation("treatment", 0, 0.5),
            ]
        )
        self.assertEqual(empty_srm.status_code, "EMPTY_TRAFFIC")
        self.assertFalse(empty_srm.is_srm_alert)

        empty_tel = self.watchdog.summarize_telemetry("empty_cohort", [])
        self.assertEqual(empty_tel.status_code, "EMPTY_SERIES")
        self.assertTrue(empty_tel.zero_variance_guarded)

    def test_non_finite_or_single_bucket_raises(self) -> None:
        with self.assertRaises(SrmValidationError):
            welford_reduce([1.0, float("nan")])
        with self.assertRaises(SrmValidationError):
            self.watchdog.evaluate_srm([SrmBucketObservation("only_one", 100, 1.0)])


if __name__ == "__main__":
    unittest.main()
