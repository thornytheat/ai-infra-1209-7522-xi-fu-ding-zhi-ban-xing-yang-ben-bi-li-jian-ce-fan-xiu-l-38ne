"""End-to-end tests for batched settlement, sharded uplift, and rollback adjudication."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from tailor_fit_ab.bespoke_ab_ledger.service import compute_voucher_id
from tailor_fit_ab.pipeline import TailorFitOrchestrator
from tailor_fit_ab.server import create_server


class TestBatchWorkflowsEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(__file__).resolve().parents[1]
        self.orch = TailorFitOrchestrator(
            db_path=Path(self.tmp_dir.name) / "batch.sqlite3",
            config_dir=self.root / "configs",
            sample_dir=self.root / "sample_data",
            export_dir=Path(self.tmp_dir.name) / "exports",
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_batch_retry_with_voucher_records_once(self) -> None:
        payload = {
            "batch_id": "BATCH-E2E-1",
            "exp_id": "EXP_SAVILE_ARMHOLE_V2",
            "candidate_block": "BLK_HIGH_ARMHOLE_SLIM",
            "observations": [
                {"order_id": "ORD-1", "alteration_rate": 0.04},
                {"order_id": "ORD-2", "alteration_rate": 0.05},
                {"order_id": "ORD-3", "alteration_rate": 0.06},
            ],
        }
        payload["voucher"] = compute_voucher_id("BATCH-E2E-1", "EXP_SAVILE_ARMHOLE_V2", "BREAKER_BATCH")
        first = self.orch.evaluate_alteration_batch(payload)
        retry = self.orch.evaluate_alteration_batch(payload)
        self.assertEqual(first["ledger_seq"], retry["ledger_seq"])
        self.assertEqual(first["ledger_entry_hash"], retry["ledger_entry_hash"])
        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(retry["idempotent_replay"])
        self.assertEqual(len(self.orch.ledger.list_records()), 1)
        self.assertAlmostEqual(first["verdict"]["aggregate_alteration_rate"], 0.05, places=6)

    def test_late_rework_after_rollback_is_fenced(self) -> None:
        self.orch.transition_experiment(
            {
                "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                "action": "ROLLBACK",
                "expected_rev": 1,
                "reason": "audit",
            }
        )
        out = self.orch.evaluate_alteration_guard(
            {
                "order_id": "ORD-LATE-1",
                "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                "candidate_block": "BLK_HIGH_ARMHOLE_SLIM",
                "alteration_rate": 0.9,
                "risk_logits": [0.1, -0.05, 0.02],
                "telemetry_z_norm": 9.0,
            }
        )
        cert = out["certificate"]
        self.assertTrue(cert["stale_fenced"])
        self.assertFalse(cert["tripped"])
        self.assertEqual(cert["effective_block"], "baseline_bespoke_block")

    def test_old_version_evaluation_cannot_stop_live_block(self) -> None:
        self.orch.transition_experiment(
            {
                "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                "action": "ROLLOUT",
                "expected_rev": 1,
                "target_block": "BLK_SAVILE_V3",
                "reason": "promote",
            }
        )
        old = self.orch.evaluate_alteration_guard(
            {
                "order_id": "ORD-OLD-1",
                "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                "candidate_block": "BLK_HIGH_ARMHOLE_SLIM",
                "alteration_rate": 0.9,
                "risk_logits": [10.5, -1.0, -2.0],
            }
        )
        self.assertTrue(old["certificate"]["stale_fenced"])
        self.assertFalse(old["certificate"]["tripped"])
        self.assertEqual(old["certificate"]["effective_block"], "BLK_SAVILE_V3")

        live = self.orch.evaluate_alteration_guard(
            {
                "order_id": "ORD-NEW-1",
                "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                "candidate_block": "BLK_SAVILE_V3",
                "alteration_rate": 0.9,
                "risk_logits": [10.5, -1.0, -2.0],
            }
        )
        self.assertTrue(live["certificate"]["tripped"])
        self.assertFalse(live["certificate"]["stale_fenced"])

    def test_http_batch_sharded_and_adjudication_routes(self) -> None:
        server = create_server(host="127.0.0.1", port=0, orchestrator=self.orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(path: str, body: dict) -> dict:
            req = Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            batch_body = {
                "batch_id": "HTTP-BATCH-1",
                "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                "candidate_block": "BLK_HIGH_ARMHOLE_SLIM",
                "observations": [{"order_id": "O1", "alteration_rate": 0.04}],
            }
            r1 = post("/api/tailor/breaker/batch", batch_body)
            r2 = post("/api/tailor/breaker/batch", batch_body)
            self.assertEqual(r1["ledger_seq"], r2["ledger_seq"])
            self.assertTrue(r2["idempotent_replay"])

            sharded = post(
                "/api/tailor/uplift/sharded",
                {
                    "control_shards": [
                        {"cohort_name": "ctrl", "fit_successes": 120, "alterations": 12, "total_orders": 130},
                        {"cohort_name": "ctrl", "fit_successes": 60, "alterations": 6, "total_orders": 70},
                    ],
                    "treatment_shards": [
                        {"cohort_name": "trt", "fit_successes": 0, "alterations": 0, "total_orders": 0},
                        {"cohort_name": "trt", "fit_successes": 191, "alterations": 9, "total_orders": 200},
                    ],
                },
            )
            self.assertIn(sharded["status_code"], {"UPLIFT_PASSED", "UPLIFT_GUARDRAIL_BLOCKED"})

            adj = post(
                "/api/tailor/rollback/adjudicate",
                {
                    "job_id": "JOB-1",
                    "evidences": [
                        {
                            "atelier_id": "AT_SMALL",
                            "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                            "block_id": "BLK_HIGH_ARMHOLE_SLIM",
                            "control_orders": 4,
                            "control_alterations": 0,
                            "treatment_orders": 8,
                            "treatment_alterations": 0,
                        },
                        {
                            "atelier_id": "AT_SPIKE",
                            "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                            "block_id": "BLK_HIGH_ARMHOLE_SLIM",
                            "control_orders": 40,
                            "control_alterations": 2,
                            "treatment_orders": 40,
                            "treatment_alterations": 8,
                            "borrowed_orders": 400,
                            "borrowed_alterations": 4,
                        },
                    ],
                },
            )
            self.assertEqual(adj["rollback_ateliers"], ["AT_SPIKE"])
            self.assertEqual(adj["continue_ateliers"], ["AT_SMALL"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
