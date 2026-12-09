"""Unit tests for suit_exp_registry and SQLite WAL optimistic locking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tailor_fit_ab.alter_fault_breaker.contracts import (
    BreakerEvaluationRequest,
    BreakerGuardrailConfig,
)
from tailor_fit_ab.alter_fault_breaker.service import AlterFaultBreaker
from tailor_fit_ab.bespoke_ab_ledger.service import BespokeAbLedger
from tailor_fit_ab.block_ortho_matrix.contracts import LayerCandidate
from tailor_fit_ab.block_ortho_matrix.service import BlockOrthoMatrix
from tailor_fit_ab.suit_exp_registry.contracts import (
    RegistryValidationError,
    TransitionCommand,
)
from tailor_fit_ab.suit_exp_registry.service import SuitExpRegistry
from tailor_fit_ab.suit_wal_store import (
    RevisionConflictError,
    SuitWalStore,
)


class TestSuitExpRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "registry.sqlite3"
        self.store = SuitWalStore(self.db_path)
        self.matrix = BlockOrthoMatrix()
        self.breaker = AlterFaultBreaker()
        self.ledger = BespokeAbLedger(store=self.store)
        self.registry = SuitExpRegistry(
            store=self.store,
            matrix_service=self.matrix,
            breaker_service=self.breaker,
            ledger_service=self.ledger,
            baseline_block="baseline_bespoke_block",
        )
        self.seed_hash = self.registry.seed_catalog(
            [
                {
                    "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                    "layer_id": "layer_shoulder_pad",
                    "exclusivity_domain": "dom_upper_block_core",
                    "pattern_block": "BLK_HIGH_ARMHOLE_SLIM",
                    "priority_rank": 90,
                    "guardrail_cap": 0.085,
                }
            ]
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_optimistic_lock_and_blocker_path_fallback(self) -> None:
        receipt = self.registry.transition(
            TransitionCommand(
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                action="TRIP",
                expected_rev=1,
                actor="qa_supervisor",
                reason="rework_spike",
            )
        )
        self.assertEqual(receipt.new_rev, 2)
        self.assertEqual(receipt.new_status, "TRIPPED")
        self.assertEqual(receipt.active_block, "baseline_bespoke_block")

        with self.assertRaises(RevisionConflictError):
            self.registry.transition(
                TransitionCommand(
                    exp_id="EXP_SAVILE_ARMHOLE_V2",
                    action="ROLLOUT",
                    expected_rev=1,
                    actor="stale_worker",
                    reason="stale_retry",
                )
            )

        blocker = Path(self.tmp_dir.name) / "blocker"
        blocker.write_text("regular_file_blocker", encoding="utf-8")
        degraded_store = SuitWalStore(blocker / "nested.sqlite")
        self.assertTrue(degraded_store.degraded_storage)
        self.assertTrue(degraded_store.active_db_path.exists())
        degraded_reg = SuitExpRegistry(store=degraded_store)
        degraded_reg.seed_catalog(
            [
                {
                    "exp_id": "EXP_FALLBACK",
                    "layer_id": "layer_drop",
                    "exclusivity_domain": "dom_drop",
                    "pattern_block": "BLK_TAPER",
                }
            ]
        )
        rec = degraded_reg.get_experiment("EXP_FALLBACK")
        self.assertIsNotNone(rec)

    def test_transition_invalidates_downstream_caches(self) -> None:
        cands = [
            LayerCandidate("EXP_SAVILE_ARMHOLE_V2", "layer_shoulder_pad", "dom_upper_block_core", "BLK_HIGH_ARMHOLE_SLIM", 90, 0.85, False, self.seed_hash)
        ]
        self.matrix.arbitrate(cands, config_hash=self.seed_hash)
        self.breaker.evaluate(
            BreakerEvaluationRequest("ORD-1", "EXP_SAVILE_ARMHOLE_V2", "BLK_HIGH_ARMHOLE_SLIM", 0.04, (10.0, -1.0)),
            config=BreakerGuardrailConfig(config_hash=self.seed_hash),
        )
        self.ledger.verify_chain(config_hash=self.seed_hash)

        self.assertEqual(self.matrix.cache_size, 1)
        self.assertEqual(self.breaker.cache_size, 1)
        self.assertEqual(self.ledger.cache_size, 1)

        receipt = self.registry.transition(
            TransitionCommand(
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                action="ROLLBACK",
                expected_rev=1,
                actor="ops",
                reason="policy_shift",
            )
        )
        self.assertNotEqual(receipt.new_config_hash, self.seed_hash)
        self.assertEqual(
            receipt.invalidated_caches,
            ("block_ortho_matrix", "alter_fault_breaker", "bespoke_ab_ledger"),
        )
        self.assertEqual(self.matrix.cache_size, 0)
        self.assertEqual(self.breaker.cache_size, 0)
        self.assertEqual(self.ledger.cache_size, 0)

    def test_rollout_and_guardrail_update_lifecycle(self) -> None:
        r1 = self.registry.transition(
            TransitionCommand(
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                action="UPDATE_GUARDRAIL",
                expected_rev=1,
                guardrail_cap=0.065,
                reason="tighten_cap",
            )
        )
        self.assertAlmostEqual(r1.guardrail_cap, 0.065)
        r2 = self.registry.transition(
            TransitionCommand(
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                action="ROLLOUT",
                expected_rev=2,
                target_block="BLK_SAVILE_V3",
                reason="promote_v3",
            )
        )
        self.assertEqual(r2.new_status, "ACTIVE")
        self.assertEqual(r2.active_block, "BLK_SAVILE_V3")

    def test_list_and_get_experiments(self) -> None:
        exps = self.registry.list_experiments()
        self.assertEqual(len(exps), 1)
        self.assertEqual(exps[0].exp_id, "EXP_SAVILE_ARMHOLE_V2")
        self.assertIsNone(self.registry.get_experiment("MISSING_EXP"))

    def test_invalid_transition_command_rejected(self) -> None:
        with self.assertRaises(RegistryValidationError):
            self.registry.transition(
                TransitionCommand(
                    exp_id="EXP_SAVILE_ARMHOLE_V2",
                    action="UNKNOWN_OP",
                    expected_rev=1,
                )
            )
        with self.assertRaises(RegistryValidationError):
            self.registry.transition(
                TransitionCommand(
                    exp_id="EXP_SAVILE_ARMHOLE_V2",
                    action="UPDATE_GUARDRAIL",
                    expected_rev=1,
                    guardrail_cap=None,
                )
            )

    def test_unknown_experiment_raises_validation_error(self) -> None:
        with self.assertRaises(RegistryValidationError):
            self.registry.transition(
                TransitionCommand(
                    exp_id="EXP_DOES_NOT_EXIST",
                    action="TRIP",
                    expected_rev=1,
                )
            )


if __name__ == "__main__":
    unittest.main()
