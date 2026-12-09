"""Unit tests for batched breaker settlement, version fencing, and voucher idempotency."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tailor_fit_ab.alter_fault_breaker.contracts import (
    BreakerEvaluationRequest,
    BreakerGuardrailConfig,
    BreakerOrderObservation,
)
from tailor_fit_ab.alter_fault_breaker.service import AlterFaultBreaker
from tailor_fit_ab.bespoke_ab_ledger.service import BespokeAbLedger, compute_voucher_id
from tailor_fit_ab.suit_wal_store import SuitWalStore


def _config(hash_: str = "cfg_v1") -> BreakerGuardrailConfig:
    return BreakerGuardrailConfig(config_hash=hash_)


def _obs(idx: int, rate: float, **kwargs) -> BreakerOrderObservation:
    return BreakerOrderObservation(
        order_id=f"ORD-BATCH-{idx:04d}",
        alteration_rate=rate,
        **kwargs,
    )


class TestBatchedBreaker(unittest.TestCase):
    def setUp(self) -> None:
        self.breaker = AlterFaultBreaker(default_config=_config())

    def test_batch_matches_whole_regardless_of_shard_order_and_empty_shards(self) -> None:
        cfg = _config()
        observations = [_obs(i, 0.04 if i % 2 else 0.05) for i in range(101)]
        whole = self.breaker.evaluate_batch(observations, "BLK_HIGH_ARMHOLE_SLIM", config=cfg)

        # Same batch split into shards, shuffled, with empty shards interleaved.
        acc = self.breaker.new_batch_accumulator(cfg)
        for shard in ([], observations[:40], [], observations[40:81], observations[81:], []):
            for item in reversed(shard):
                acc.add_observation(item)
        sharded = acc.verdict("BLK_HIGH_ARMHOLE_SLIM")
        self.assertEqual(whole.to_dict(), sharded.to_dict())
        self.assertAlmostEqual(sharded.aggregate_alteration_rate, 0.04505, places=6)

    def test_batch_rate_breach_flips_only_on_aggregate(self) -> None:
        # Sample-weighted whole-batch rate is what decides, not one outlier order.
        cfg = _config()
        observations = [
            _obs(0, 0.20, sample_count=1),
            *[_obs(i, 0.04, sample_count=1) for i in range(1, 101)],
        ]
        verdict = self.breaker.evaluate_batch(observations, "BLK", config=cfg)
        self.assertAlmostEqual(verdict.aggregate_alteration_rate, (0.20 + 0.04 * 100) / 101, places=6)
        self.assertFalse(verdict.tripped)
        # The same single order evaluated alone would trip; the batch does not,
        # because the aggregate is what the whole-batch settlement sees.
        lone = self.breaker.evaluate_batch(observations[:1], "BLK", config=cfg)
        self.assertTrue(lone.tripped)

    def test_stale_version_observations_are_fenced_not_alerting(self) -> None:
        cfg = _config()
        acc = self.breaker.new_batch_accumulator(cfg, active_rev=5)
        acc.add_observation(_obs(1, 0.04, observed_rev=5))
        acc.add_observation(_obs(2, 0.50, observed_rev=3))  # late rework from old rev
        verdict = acc.verdict("BLK")
        self.assertEqual(verdict.ignored_stale_orders, 1)
        self.assertFalse(verdict.tripped)
        self.assertAlmostEqual(verdict.aggregate_alteration_rate, 0.04, places=6)

    def test_stale_config_hash_fenced(self) -> None:
        cfg = _config("live_v2")
        acc = self.breaker.new_batch_accumulator(cfg, active_rev=2)
        acc.add_observation(_obs(1, 0.04, config_hash="live_v2"))
        acc.add_observation(_obs(2, 0.60, config_hash="retired_v1"))
        verdict = acc.verdict("BLK")
        self.assertEqual(verdict.ignored_stale_orders, 1)
        self.assertFalse(verdict.tripped)

    def test_single_order_version_fence_cannot_trip_live_block(self) -> None:
        cfg = _config()
        cert = self.breaker.evaluate(
            BreakerEvaluationRequest(
                order_id="ORD-LATE",
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                candidate_block="BLK_HIGH_ARMHOLE_SLIM",
                alteration_rate=0.9,
                risk_logits=(0.1, -0.05, 0.02),
                telemetry_z_norm=9.0,
                observed_rev=3,
            ),
            config=cfg,
            active_rev=5,
            active_config_hash=cfg.config_hash,
            current_block="BLK_SAVILE_V3",
        )
        self.assertTrue(cert.stale_fenced)
        self.assertFalse(cert.tripped)
        self.assertEqual(cert.effective_block, "BLK_SAVILE_V3")
        self.assertEqual(cert.trip_reasons, ())

    def test_empty_batch_is_not_a_trip(self) -> None:
        verdict = self.breaker.evaluate_batch([], "BLK", config=_config())
        self.assertFalse(verdict.tripped)
        self.assertEqual(verdict.total_orders, 0)

    def test_100k_orders_extra_peak_memory_under_16mb(self) -> None:
        import gc
        import tracemalloc

        breaker = AlterFaultBreaker(default_config=_config())
        cfg = _config()

        def stream():
            for idx in range(100_000):
                yield BreakerOrderObservation(
                    order_id=f"ORD-{idx}",
                    alteration_rate=0.05,
                    risk_logits=(10.5, -1.0, -2.0),
                    telemetry_z_norm=0.2,
                )

        gc.collect()
        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        verdict = breaker.evaluate_batch(stream(), "BLK", config=cfg)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(verdict.total_orders, 100_000)
        self.assertAlmostEqual(verdict.aggregate_alteration_rate, 0.05, places=6)
        self.assertLess((peak - baseline) / (1024 * 1024), 16.0)


class TestVoucherIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.store = SuitWalStore(Path(self.tmp_dir.name) / "voucher.sqlite3")
        self.ledger = BespokeAbLedger(store=self.store)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_retry_with_same_voucher_takes_effect_once(self) -> None:
        voucher = compute_voucher_id("BATCH-7", "EXP_SAVILE_ARMHOLE_V2", "BREAKER_BATCH")
        first = self.ledger.record_event(
            "BREAKER_BATCH", "BATCH-7", "EXP_SAVILE_ARMHOLE_V2", "BLK", "h1",
            {"ok": True}, voucher=voucher, batch_id="BATCH-7",
        )
        retry = self.ledger.record_event(
            "BREAKER_BATCH", "BATCH-7", "EXP_SAVILE_ARMHOLE_V2", "BLK", "h1",
            {"ok": True}, voucher=voucher, batch_id="BATCH-7",
        )
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(retry.idempotent_replay)
        self.assertEqual(first.seq_no, retry.seq_no)
        self.assertEqual(first.entry_hash, retry.entry_hash)
        self.assertEqual(len(self.ledger.list_records()), 1)
        self.assertTrue(self.ledger.verify_chain(config_hash="h1").valid)

    def test_different_vouchers_append_separately(self) -> None:
        a = self.ledger.record_event("E", "O", "X", "B", "h", {}, voucher="va")
        b = self.ledger.record_event("E", "O", "X", "B", "h", {}, voucher="vb")
        self.assertEqual(a.seq_no + 1, b.seq_no)
        self.assertEqual(len(self.ledger.list_records()), 2)

    def test_memory_ledger_voucher_replay(self) -> None:
        mem = BespokeAbLedger(store=None)
        first = mem.record_event("E", "O", "X", "B", "h", {"k": 1}, voucher="v")
        retry = mem.record_event("E", "O", "X", "B", "h", {"k": 2}, voucher="v")
        self.assertTrue(retry.idempotent_replay)
        self.assertEqual(first.entry_hash, retry.entry_hash)
        self.assertEqual(retry.payload, {"k": 1})
        self.assertEqual(len(mem.list_records()), 1)


if __name__ == "__main__":
    unittest.main()
