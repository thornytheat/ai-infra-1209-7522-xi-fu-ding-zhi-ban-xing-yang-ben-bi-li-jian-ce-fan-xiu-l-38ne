"""Unit tests for per-atelier rollback adjudication."""

from __future__ import annotations

import unittest

from tailor_fit_ab.suit_rollback_adjudicator.contracts import (
    AtelierCohortEvidence,
    RollbackAdjudicationError,
)
from tailor_fit_ab.suit_rollback_adjudicator.service import (
    AdjudicationPolicy,
    AtelierRollbackAdjudicator,
)


def _evidence(atelier: str, ctrl, ctrl_alt, trt, trt_alt, **kwargs) -> AtelierCohortEvidence:
    return AtelierCohortEvidence(
        atelier_id=atelier,
        exp_id=kwargs.pop("exp_id", "EXP_SAVILE_ARMHOLE_V2"),
        block_id=kwargs.pop("block_id", "BLK_HIGH_ARMHOLE_SLIM"),
        control_orders=ctrl,
        control_alterations=ctrl_alt,
        treatment_orders=trt,
        treatment_alterations=trt_alt,
        treatment_fit_successes=kwargs.pop("treatment_fit_successes", trt - trt_alt),
        control_fit_successes=kwargs.pop("control_fit_successes", ctrl - ctrl_alt),
        **kwargs,
    )


class TestAtelierRollbackAdjudicator(unittest.TestCase):
    def setUp(self) -> None:
        self.adj = AtelierRollbackAdjudicator(
            AdjudicationPolicy(
                max_alteration_rate=0.085,
                min_orders_per_cohort=20,
                baseline_block="baseline_bespoke_block",
            )
        )

    def test_small_store_decides_now_instead_of_waiting_for_control(self) -> None:
        # Tiny store far below the control-cohort minimum but under the cap.
        ev = _evidence("AT_SMALL_01", 4, 0, 8, 0)
        decision = self.adj.adjudicate(ev)
        self.assertEqual(decision.decision, "CONTINUE_LOCAL_CAUTIOUS")
        self.assertFalse(decision.should_rollback)
        self.assertIn("SMALL_STORE_DECIDES_NOW", decision.reasons)
        self.assertFalse(decision.sample_sufficient)
        self.assertEqual(decision.effective_block, ev.block_id)

    def test_small_store_local_spike_rolls_back(self) -> None:
        ev = _evidence("AT_SMALL_02", 5, 0, 8, 2)  # 0.25 local rate
        decision = self.adj.adjudicate(ev)
        self.assertEqual(decision.decision, "ROLLBACK")
        self.assertEqual(decision.effective_block, "baseline_bespoke_block")
        self.assertIn("LOCAL_ALTERATION_SPIKE", decision.reasons)

    def test_borrowed_samples_cannot_mask_local_spike(self) -> None:
        # Local spike, but pooled/borrowed data looks clean.
        ev = _evidence(
            "AT_SPIKE_01", 40, 2, 40, 8,  # 0.20 local
            borrowed_orders=400, borrowed_alterations=8,  # pooled 0.02
        )
        decision = self.adj.adjudicate(ev)
        self.assertEqual(decision.decision, "ROLLBACK")
        self.assertIn("POOLED_SAMPLES_CANNOT_MASK_LOCAL_SPIKE", decision.reasons)
        self.assertEqual(decision.effective_block, "baseline_bespoke_block")

    def test_small_store_borrows_healthy_samples_only_as_corroboration(self) -> None:
        ev = _evidence(
            "AT_SMALL_03", 4, 0, 8, 0,
            borrowed_orders=200, borrowed_alterations=4,
            borrowed_source_count=3,
        )
        decision = self.adj.adjudicate(ev)
        self.assertEqual(decision.decision, "CONTINUE_POOLED_CORROBORATED")
        self.assertTrue(decision.borrowed_samples_used)
        self.assertIn("POOLED_SAMPLES_CORROBORATE_CONTINUE", decision.reasons)

    def test_borrowed_spike_does_not_pass_healthy_local(self) -> None:
        ev = _evidence(
            "AT_SMALL_04", 4, 0, 8, 0,
            borrowed_orders=200, borrowed_alterations=40,  # pooled 0.192
            borrowed_source_count=3,
        )
        decision = self.adj.adjudicate(ev)
        self.assertEqual(decision.decision, "CONTINUE_LOCAL_CAUTIOUS")
        self.assertFalse(decision.borrowed_samples_used)
        self.assertIn("BORROWED_COHORT_SPIKE_NOT_ATTRIBUTABLE_TO_LOCAL", decision.reasons)

    def test_sufficient_sample_rolls_back_on_breach(self) -> None:
        ev = _evidence("AT_LARGE_01", 100, 5, 100, 15)
        decision = self.adj.adjudicate(ev)
        self.assertEqual(decision.decision, "ROLLBACK")
        self.assertTrue(decision.sample_sufficient)

    def test_sufficient_sample_continues_when_healthy(self) -> None:
        ev = _evidence("AT_LARGE_02", 100, 5, 100, 6)
        decision = self.adj.adjudicate(ev)
        self.assertFalse(decision.should_rollback)
        self.assertEqual(decision.effective_block, ev.block_id)

    def test_stale_revision_evidence_is_fenced(self) -> None:
        ev = _evidence("AT_STALE_01", 100, 5, 100, 30, observed_rev=3)
        decision = self.adj.adjudicate(ev, active_rev=7)
        self.assertEqual(decision.decision, "FENCED_STALE")
        self.assertTrue(decision.stale_fenced)
        self.assertFalse(decision.should_rollback)

    def test_stale_config_hash_evidence_is_fenced(self) -> None:
        ev = _evidence("AT_STALE_02", 100, 5, 100, 30, config_hash="old_hash")
        decision = self.adj.adjudicate(ev, active_rev=7, active_config_hash="live_hash")
        self.assertEqual(decision.decision, "FENCED_STALE")

    def test_adjudicate_many_splits_rollback_and_continue(self) -> None:
        report = self.adj.adjudicate_many(
            [
                _evidence("AT_A", 100, 5, 100, 15),
                _evidence("AT_B", 4, 0, 8, 0),
                _evidence("AT_C", 100, 5, 100, 30, observed_rev=2),
            ],
            active_revs={"EXP_SAVILE_ARMHOLE_V2": 6},
        )
        self.assertEqual(report.rollback_ateliers, ("AT_A",))
        self.assertEqual(report.continue_ateliers, ("AT_B",))
        self.assertEqual(report.stale_fenced_ateliers, ("AT_C",))
        payload = report.to_dict()
        self.assertIn("SMALL_STORE_CONTINUED_WITHOUT_FULL_CONTROL_COHORT", payload["warnings"])

    def test_invalid_evidence_rejected(self) -> None:
        with self.assertRaises(RollbackAdjudicationError):
            _evidence("", 10, 0, 10, 0).validate()
        with self.assertRaises(RollbackAdjudicationError):
            _evidence("AT_X", 10, 11, 10, 0).validate()
        with self.assertRaises(RollbackAdjudicationError):
            AdjudicationPolicy(min_orders_per_cohort=0).validate()


if __name__ == "__main__":
    unittest.main()
