"""Unit tests for tailor_ab_probe."""

from __future__ import annotations

import unittest

from tailor_fit_ab.block_ortho_matrix.contracts import LayerCandidate
from tailor_fit_ab.tailor_ab_probe.contracts import (
    ProbeSuiteConfig,
    ProbeValidationError,
)
from tailor_fit_ab.tailor_ab_probe.service import (
    TailorAbProbe,
    decimal_logsumexp_oracle,
)


class TestTailorAbProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = TailorAbProbe()

    def test_full_probe_audit_passes(self) -> None:
        report = self.probe.run_audit(ProbeSuiteConfig(num_requests=400))
        self.assertTrue(report.passed)
        self.assertTrue(report.bucket_uniform_ok)
        self.assertTrue(report.permutation_invariant)
        self.assertLess(report.extreme_logit_max_err, 1e-6)
        self.assertGreater(report.ood_rejection_rate, 0.0)

    def test_decimal_oracle_matches_extreme_values(self) -> None:
        val = decimal_logsumexp_oracle([500.0, 499.0, -500.0], temperature=1.0)
        self.assertGreater(val, 500.0)
        self.assertLess(val, 500.5)

    def test_temperature_sweep_captures_sensitivity(self) -> None:
        report = self.probe.run_audit(
            ProbeSuiteConfig(
                num_requests=200,
                temperature_grid=(0.25, 1.0, 2.5),
            )
        )
        self.assertEqual(len(report.temperature_sweep), 3)
        temps = [pt.temperature for pt in report.temperature_sweep]
        self.assertEqual(temps, [0.25, 1.0, 2.5])

    def test_custom_candidate_permutation_invariance(self) -> None:
        custom = [
            LayerCandidate("EXP_1", "layer_a", "dom_a", "BLK_1", 40, 0.9, False, "c1"),
            LayerCandidate("EXP_2", "layer_a", "dom_a", "BLK_2", 85, 0.4, False, "c1"),
            LayerCandidate("EXP_3", "layer_b", "dom_b", "BLK_3", 60, 0.5, True, "c1"),
        ]
        report = self.probe.run_audit(ProbeSuiteConfig(config_hash="c1"), candidates=custom)
        self.assertTrue(report.permutation_invariant)

    def test_bucket_uniformity_p_value_healthy(self) -> None:
        report = self.probe.run_audit(ProbeSuiteConfig(num_requests=500))
        self.assertGreater(report.bucket_p_value, 0.001)

    def test_invalid_probe_config_rejected(self) -> None:
        with self.assertRaises(ProbeValidationError):
            ProbeSuiteConfig(num_requests=5).validate()
        with self.assertRaises(ProbeValidationError):
            ProbeSuiteConfig(temperature_grid=(1.0, -0.5)).validate()


if __name__ == "__main__":
    unittest.main()
