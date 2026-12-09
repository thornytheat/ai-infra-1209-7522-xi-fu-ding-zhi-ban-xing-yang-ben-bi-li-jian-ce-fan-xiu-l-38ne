"""Unit tests for bespoke_ab_ledger."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tailor_fit_ab.bespoke_ab_ledger.contracts import (
    GENESIS_ANCHOR,
    LedgerIntegrityError,
)
from tailor_fit_ab.bespoke_ab_ledger.service import BespokeAbLedger
from tailor_fit_ab.suit_wal_store import SuitWalStore


class TestBespokeAbLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "ledger.sqlite3"
        self.store = SuitWalStore(self.db_path)
        self.ledger = BespokeAbLedger(store=self.store)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_hash_chain_continuity_across_events(self) -> None:
        r1 = self.ledger.record_event(
            event_type="ASSIGNMENT",
            order_id="ORD-101",
            exp_id="EXP_SAVILE_ARMHOLE_V2",
            block_id="BLK_HIGH_ARMHOLE_SLIM",
            config_hash="hash_1",
            payload={"slot": 1240},
        )
        r2 = self.ledger.record_event(
            event_type="BREAKER_TRIP",
            order_id="ORD-102",
            exp_id="EXP_SAVILE_ARMHOLE_V2",
            block_id="baseline_bespoke_block",
            config_hash="hash_1",
            payload={"reason": "ALTERATION_RATE_BREACH"},
        )
        self.assertEqual(r1.prev_hash, GENESIS_ANCHOR)
        self.assertEqual(r2.prev_hash, r1.entry_hash)

        audit = self.ledger.verify_chain(config_hash="hash_1")
        self.assertTrue(audit.valid)
        self.assertEqual(audit.total_records, 2)
        self.assertEqual(audit.head_hash, r2.entry_hash)

    def test_tampered_in_memory_chain_detected(self) -> None:
        mem_ledger = BespokeAbLedger(store=None)
        mem_ledger.record_event("ASSIGNMENT", "ORD-1", "EXP_A", "BLK_A", "h1", {"k": 1})
        mem_ledger.record_event("ASSIGNMENT", "ORD-2", "EXP_A", "BLK_A", "h1", {"k": 2})
        mem_ledger._memory_frames[1]["prev_hash"] = "TAMPERED_HASH"
        audit = mem_ledger.verify_chain(config_hash="h1")
        self.assertFalse(audit.valid)
        self.assertEqual(audit.broken_seq, 2)

    def test_atomic_json_export_leaves_no_temp_files(self) -> None:
        self.ledger.record_event("ASSIGNMENT", "ORD-201", "EXP_A", "BLK_A", "h_exp", {"drop": 15.0})
        export_dir = Path(self.tmp_dir.name) / "exports"
        target = export_dir / "snapshot.json"
        receipt = self.ledger.export_atomic_json(target, config_hash="h_exp")

        self.assertTrue(target.is_file())
        self.assertTrue(receipt.atomic_verified)
        self.assertTrue(receipt.chain_valid)
        self.assertEqual(receipt.record_count, 1)

        leftovers = [p for p in export_dir.iterdir() if p.name != "snapshot.json"]
        self.assertEqual(leftovers, [])
        doc = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "tailor_fit_ab.ledger_snapshot.v1")
        self.assertEqual(len(doc["records"]), 1)

    def test_summary_cache_hit_and_invalidation(self) -> None:
        self.ledger.record_event("ASSIGNMENT", "ORD-301", "EXP_A", "BLK_A", "h1", {"ok": True})
        a1 = self.ledger.verify_chain(config_hash="h1")
        a2 = self.ledger.verify_chain(config_hash="h1")
        self.assertFalse(a1.cache_hit)
        self.assertTrue(a2.cache_hit)

        cleared = self.ledger.invalidate_cache("h2")
        self.assertEqual(cleared, 1)
        a3 = self.ledger.verify_chain(config_hash="h2")
        self.assertFalse(a3.cache_hit)

    def test_list_records_preserves_sequence_order(self) -> None:
        for idx in range(1, 5):
            self.ledger.record_event("ASSIGNMENT", f"ORD-{idx}", "EXP_A", "BLK_A", "h1", {"idx": idx})
        records = self.ledger.list_records()
        self.assertEqual([r.seq_no for r in records], [1, 2, 3, 4])

    def test_empty_event_or_order_rejected(self) -> None:
        with self.assertRaises(LedgerIntegrityError):
            self.ledger.record_event("", "ORD-1", "EXP_A", "BLK_A", "h1", {})


if __name__ == "__main__":
    unittest.main()
