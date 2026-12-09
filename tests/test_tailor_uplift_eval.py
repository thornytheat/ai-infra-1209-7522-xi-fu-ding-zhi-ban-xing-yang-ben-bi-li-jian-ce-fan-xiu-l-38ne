"""Unit tests for tailor_uplift_eval."""

from __future__ import annotations

import unittest

from tailor_fit_ab.tailor_uplift_eval.contracts import (
    CohortOutcome,
    UpliftValidationError,
)
from tailor_fit_ab.tailor_uplift_eval.service import (
    TailorUpliftEvaluator,
    compute_brier_score,
    compute_ece_score,
)


class TestTailorUpliftEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = TailorUpliftEvaluator(
            max_allowed_alter_delta=0.015,
            max_ece=0.08,
            min_orders_per_cohort=20,
        )

    def test_healthy_uplift_passes_guardrail(self) -> None:
        ctrl = CohortOutcome(
            cohort_name="control_classic",
            fit_successes=180,
            alterations=20,
            total_orders=200,
            predicted_probs=(0.10, 0.08, 0.12, 0.10),
            actual_labels=(0, 0, 0, 0),
        )
        trt = CohortOutcome(
            cohort_name="high_armhole_taper",
            fit_successes=192,
            alterations=8,
            total_orders=200,
            predicted_probs=(0.04, 0.05, 0.03, 0.04),
            actual_labels=(0, 0, 0, 0),
        )
        rep = self.evaluator.evaluate(ctrl, trt)
        self.assertEqual(rep.status_code, "UPLIFT_PASSED")
        self.assertTrue(rep.guardrail_passed)
        self.assertGreater(rep.relative_fit_uplift, 0.0)
        self.assertLess(rep.absolute_alter_diff, 0.0)

    def test_empty_and_all_negative_cohort_guards(self) -> None:
        empty_ctrl = CohortOutcome("ctrl", 0, 0, 0)
        trt = CohortOutcome("trt", 18, 2, 20)
        rep_empty = self.evaluator.evaluate(empty_ctrl, trt)
        self.assertEqual(rep_empty.status_code, "EMPTY_COHORT")
        self.assertFalse(rep_empty.guardrail_passed)
        self.assertEqual(rep_empty.relative_fit_uplift, 0.0)

        neg_ctrl = CohortOutcome("ctrl", 0, 30, 30, (0.9, 0.9), (1, 1))
        neg_trt = CohortOutcome("trt", 0, 25, 25, (0.9, 0.9), (1, 1))
        rep_neg = self.evaluator.evaluate(neg_ctrl, neg_trt)
        self.assertEqual(rep_neg.status_code, "ALL_NEGATIVE_BUCKET")
        self.assertFalse(rep_neg.guardrail_passed)
        self.assertEqual(rep_neg.relative_fit_uplift, 0.0)

    def test_alteration_delta_breach_blocks_rollout(self) -> None:
        ctrl = CohortOutcome("ctrl", 95, 5, 100)
        trt = CohortOutcome("trt", 85, 15, 100)
        rep = self.evaluator.evaluate(ctrl, trt)
        self.assertEqual(rep.status_code, "UPLIFT_GUARDRAIL_BLOCKED")
        self.assertFalse(rep.guardrail_passed)

    def test_ece_and_brier_computation(self) -> None:
        probs = [0.1, 0.1, 0.9, 0.9]
        labels = [0, 0, 1, 1]
        ece = compute_ece_score(probs, labels, num_bins=10)
        brier = compute_brier_score(probs, labels)
        self.assertAlmostEqual(ece, 0.1, places=6)
        self.assertAlmostEqual(brier, 0.01, places=6)

    def test_low_volume_cohort_emits_warning(self) -> None:
        ctrl = CohortOutcome("ctrl", 9, 1, 10)
        trt = CohortOutcome("trt", 10, 0, 10)
        rep = self.evaluator.evaluate(ctrl, trt)
        self.assertIn("LOW_COHORT_SAMPLE_VOLUME", rep.warnings)
        self.assertFalse(rep.guardrail_passed)

    def test_invalid_cohort_counts_rejected(self) -> None:
        with self.assertRaises(UpliftValidationError):
            CohortOutcome("bad", 25, 0, 20).validate()
        with self.assertRaises(UpliftValidationError):
            CohortOutcome("bad", 5, 0, 10, (0.5,), (0, 1)).validate()


if __name__ == "__main__":
    unittest.main()
