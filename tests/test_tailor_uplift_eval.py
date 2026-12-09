"""Unit tests for tailor_uplift_eval."""

from __future__ import annotations

import unittest

from tailor_fit_ab.tailor_uplift_eval.contracts import (
    CohortOutcome,
    UpliftBatch,
    UpliftValidationError,
)
from tailor_fit_ab.tailor_uplift_eval.service import (
    CalibrationAccumulator,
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

    def test_sharded_matches_whole_batch_regardless_of_order_and_empty_shards(self) -> None:
        ctrl = CohortOutcome(
            "control_classic", 182, 18, 200,
            (0.09, 0.08, 0.09, 0.07, 0.08, 0.09, 0.08, 0.09, 0.07, 0.08),
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
        )
        trt = CohortOutcome(
            "high_armhole_taper", 191, 9, 200,
            (0.05, 0.04, 0.06, 0.05, 0.04), (0, 0, 0, 0, 0),
        )
        whole = self.evaluator.evaluate(ctrl, trt)

        ctrl_shards = (
            CohortOutcome("control_classic", 0, 0, 0),
            CohortOutcome("control_classic", 60, 6, 70, (0.09, 0.08, 0.09), (0, 0, 0)),
            CohortOutcome("control_classic", 122, 12, 130, (0.07, 0.08, 0.09, 0.08, 0.09, 0.07, 0.08), (0, 0, 0, 0, 0, 0, 1)),
        )
        trt_shards = (
            CohortOutcome("high_armhole_taper", 191, 9, 200, (0.05, 0.04, 0.06, 0.05, 0.04), (0, 0, 0, 0, 0)),
            CohortOutcome("high_armhole_taper", 0, 0, 0),
        )
        # Any chunk order, empty shards included, must reproduce the whole report.
        batched = self.evaluator.evaluate_sharded(ctrl_shards, trt_shards)
        self.assertEqual(whole.to_dict(), batched.to_dict())

        reordered = self.evaluator.evaluate_batch(
            UpliftBatch(
                control_shards=tuple(reversed(ctrl_shards)),
                treatment_shards=tuple(reversed(trt_shards)),
            )
        )
        self.assertEqual(whole.to_dict(), reordered.to_dict())

    def test_empty_shards_do_not_flip_empty_cohort_status(self) -> None:
        rep = self.evaluator.evaluate_sharded(
            [CohortOutcome("ctrl", 0, 0, 0)],
            [CohortOutcome("trt", 0, 0, 0)],
        )
        self.assertEqual(rep.status_code, "EMPTY_COHORT")

    def test_merged_calibration_accumulator_is_associative(self) -> None:
        probs = [0.1, 0.1, 0.9, 0.9]
        labels = [0, 0, 1, 1]
        a = CalibrationAccumulator()
        a.add_samples(probs[:2], labels[:2])
        b = CalibrationAccumulator()
        b.add_samples(probs[2:], labels[2:])
        c = CalibrationAccumulator()
        c.add_samples(probs, labels)
        self.assertAlmostEqual(a.merged(b).ece(), c.ece(), places=12)
        self.assertAlmostEqual(a.merged(b).brier(), c.brier(), places=12)

    def test_100k_streamed_orders_extra_peak_memory_under_16mb(self) -> None:
        import gc
        import tracemalloc

        from tailor_fit_ab.tailor_uplift_eval.service import CohortAggregate

        ctrl = CohortAggregate("control_classic")
        trt = CohortAggregate("high_armhole_taper")

        def fold() -> None:
            for _ in range(100_000):
                ctrl.add_counts(1, 0, 1)
                ctrl.add_order(0.08, 0)
                trt.add_counts(1, 0, 1)
                trt.add_order(0.05, 0)

        gc.collect()
        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        fold()
        rep = self.evaluator.evaluate_aggregates(ctrl, trt)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(ctrl.total_orders, 100_000)
        self.assertEqual(rep.status_code, "UPLIFT_PASSED")
        self.assertLess((peak - baseline) / (1024 * 1024), 16.0)


if __name__ == "__main__":
    unittest.main()
