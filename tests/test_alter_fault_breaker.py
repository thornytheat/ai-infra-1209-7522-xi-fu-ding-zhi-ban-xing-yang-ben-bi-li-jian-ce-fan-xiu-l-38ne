"""Unit tests for alter_fault_breaker."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal, localcontext

from tailor_fit_ab.alter_fault_breaker.contracts import (
    BreakerEvaluationRequest,
    BreakerGuardrailConfig,
    BreakerValidationError,
)
from tailor_fit_ab.alter_fault_breaker.service import (
    AlterFaultBreaker,
    helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)


def _decimal_lse(logits: list[float], temp: float = 1.0) -> float:
    with localcontext() as ctx:
        ctx.prec = 50
        t_dec = Decimal(str(temp))
        scaled = [Decimal(str(x)) / t_dec for x in logits]
        m = max(scaled)
        total = sum((v - m).exp() for v in scaled)
        return float(m + total.ln())


class TestAlterFaultBreaker(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BreakerGuardrailConfig(
            max_alteration_rate=0.085,
            max_helmholtz_energy=-2.5,
            max_z_norm=3.5,
            temperature=1.0,
            baseline_block="baseline_bespoke_block",
            config_hash="cfg_v1",
        )
        self.breaker = AlterFaultBreaker(default_config=self.config)

    def test_shifted_logsumexp_extreme_logits_vs_decimal(self) -> None:
        pos_logits = [500.0, 498.5, -500.0]
        neg_logits = [-500.0, -499.0, -504.0]
        for logits in (pos_logits, neg_logits):
            lse = shifted_logsumexp(logits, temperature=1.0)
            oracle = _decimal_lse(logits, temp=1.0)
            self.assertTrue(math.isfinite(lse))
            self.assertLess(abs(lse - oracle), 1e-6)

            probs = shifted_softmax(logits, temperature=1.0)
            self.assertTrue(all(math.isfinite(p) for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=6)

    def test_helmholtz_free_energy_and_znorm_ood_trip(self) -> None:
        in_dist_fe = helmholtz_free_energy([11.5, -1.8, -3.2], temperature=1.0)
        ood_fe = helmholtz_free_energy([0.1, -0.05, 0.02], temperature=1.0)
        self.assertLess(in_dist_fe, -2.5)
        self.assertGreater(ood_fe, -2.5)

        cert = self.breaker.evaluate(
            BreakerEvaluationRequest(
                order_id="ORD-OOD-77",
                exp_id="EXP_NEAPOLITAN_SPALLA_V1",
                candidate_block="BLK_SOFT_NEAPOLITAN",
                alteration_rate=0.045,
                risk_logits=(0.1, -0.05, 0.02),
                telemetry_z_norm=4.2,
            ),
            config=self.config,
        )
        self.assertTrue(cert.tripped)
        self.assertTrue(cert.ood_rejected)
        self.assertIn("HELMHOLTZ_OOD_REJECT", cert.trip_reasons)
        self.assertIn("TELEMETRY_ZNORM_OOD", cert.trip_reasons)
        self.assertEqual(cert.effective_block, "baseline_bespoke_block")

    def test_alteration_rate_breach_trips_to_baseline(self) -> None:
        cert = self.breaker.evaluate(
            BreakerEvaluationRequest(
                order_id="ORD-REWORK-99",
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                candidate_block="BLK_HIGH_ARMHOLE_SLIM",
                alteration_rate=0.125,
                risk_logits=(10.5, -1.0, -2.0),
                telemetry_z_norm=0.4,
            ),
            config=self.config,
        )
        self.assertTrue(cert.tripped)
        self.assertFalse(cert.ood_rejected)
        self.assertEqual(cert.trip_reasons, ("ALTERATION_RATE_BREACH",))
        self.assertEqual(cert.effective_block, "baseline_bespoke_block")

    def test_healthy_order_passes_without_trip(self) -> None:
        cert = self.breaker.evaluate(
            BreakerEvaluationRequest(
                order_id="ORD-OK-10",
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                candidate_block="BLK_HIGH_ARMHOLE_SLIM",
                alteration_rate=0.042,
                risk_logits=(11.5, -1.8, -3.2),
                telemetry_z_norm=0.35,
            ),
            config=self.config,
        )
        self.assertFalse(cert.tripped)
        self.assertFalse(cert.ood_rejected)
        self.assertEqual(cert.effective_block, "BLK_HIGH_ARMHOLE_SLIM")

    def test_config_hash_cache_and_invalidation(self) -> None:
        req = BreakerEvaluationRequest(
            order_id="ORD-CACHE-1",
            exp_id="EXP_SAVILE_ARMHOLE_V2",
            candidate_block="BLK_HIGH_ARMHOLE_SLIM",
            alteration_rate=0.04,
            risk_logits=(10.0, -1.0, -2.0),
        )
        c1 = self.breaker.evaluate(req, config=self.config)
        c2 = self.breaker.evaluate(req, config=self.config)
        self.assertFalse(c1.cache_hit)
        self.assertTrue(c2.cache_hit)

        self.breaker.invalidate_cache("cfg_v2")
        c3 = self.breaker.evaluate(
            req,
            config=BreakerGuardrailConfig(config_hash="cfg_v2"),
        )
        self.assertFalse(c3.cache_hit)
        self.assertEqual(c3.config_hash, "cfg_v2")

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(BreakerValidationError):
            shifted_logsumexp([], temperature=1.0)
        with self.assertRaises(BreakerValidationError):
            BreakerGuardrailConfig(max_alteration_rate=1.5).validate()


if __name__ == "__main__":
    unittest.main()
