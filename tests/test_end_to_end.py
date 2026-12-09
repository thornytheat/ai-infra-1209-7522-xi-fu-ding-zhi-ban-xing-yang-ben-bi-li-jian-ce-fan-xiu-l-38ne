"""End-to-end integration tests for CLI, HTTP server, and orchestrator."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tailor_fit_ab.cli import main as cli_main
from tailor_fit_ab.pipeline import TailorFitOrchestrator
from tailor_fit_ab.server import create_server


class TestTailorFitEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e.sqlite3"
        self.export_dir = Path(self.tmp_dir.name) / "exports"
        self.project_root = Path(__file__).resolve().parents[1]
        self.config_dir = self.project_root / "configs"
        self.sample_dir = self.project_root / "sample_data"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _run_cli(self, args: list[str]) -> dict:
        buf = io.StringIO()
        full_args = [
            "--db-path",
            str(self.db_path),
            "--config-dir",
            str(self.config_dir),
            "--sample-dir",
            str(self.sample_dir),
            "--export-dir",
            str(self.export_dir),
            *args,
        ]
        with redirect_stdout(buf):
            code = cli_main(full_args)
        self.assertEqual(code, 0)
        return json.loads(buf.getvalue())

    def test_cli_demo_and_degraded_subcommands(self) -> None:
        demo_out = self._run_cli(["demo"])
        self.assertEqual(demo_out["status"], "ok")
        self.assertTrue(demo_out["ledger_chain"]["valid"])
        self.assertTrue(demo_out["probe_audit"]["passed"])
        self.assertTrue(Path(demo_out["export_receipt"]["output_path"]).is_file())

        deg_out = self._run_cli(["degraded"])
        self.assertEqual(deg_out["status"], "degraded_cases_verified")
        self.assertTrue(deg_out["srm_skew_alert"]["is_srm_alert"])
        self.assertTrue(deg_out["zero_variance_telemetry"]["zero_variance_guarded"])
        self.assertEqual(deg_out["empty_cohort_uplift"]["status_code"], "EMPTY_COHORT")
        self.assertEqual(deg_out["all_negative_uplift"]["status_code"], "ALL_NEGATIVE_BUCKET")
        self.assertTrue(deg_out["ood_and_rate_breaker_trip"]["certificate"]["tripped"])
        self.assertTrue(deg_out["order_invariant_match"])

    def test_cli_assign_breaker_eval_subcommands(self) -> None:
        assign_out = self._run_cli(
            [
                "assign",
                "--order-id",
                "ORD-CLI-88",
                "--fitter-id",
                "FTR-SH-019",
                "--chest-cm",
                "102.0",
                "--waist-cm",
                "86.0",
            ]
        )
        self.assertEqual(assign_out["ticket"]["order_id"], "ORD-CLI-88")

        brk_out = self._run_cli(
            [
                "breaker",
                "--order-id",
                "ORD-CLI-88",
                "--alteration-rate",
                "0.15",
            ]
        )
        self.assertTrue(brk_out["certificate"]["tripped"])
        self.assertEqual(brk_out["certificate"]["effective_block"], "baseline_bespoke_block")

        eval_out = self._run_cli(["eval", "--cohort-key", "healthy"])
        self.assertEqual(eval_out["status_code"], "UPLIFT_PASSED")

    def test_http_server_routes_and_error_handling(self) -> None:
        orch = TailorFitOrchestrator(
            db_path=self.db_path,
            config_dir=self.config_dir,
            sample_dir=self.sample_dir,
            export_dir=self.export_dir,
        )
        server = create_server(host="127.0.0.1", port=0, orchestrator=orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "healthy")

            with urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                routes = json.loads(resp.read().decode("utf-8"))
                paths = {r["path"] for r in routes["routes"]}
                self.assertIn("/api/tailor/pipeline/run", paths)

            req_ok = Request(
                f"http://127.0.0.1:{port}/api/tailor/pipeline/run",
                data=json.dumps(
                    {
                        "order_id": "ORD-HTTP-1",
                        "fitter_id": "FTR-SH-019",
                        "timestamp": "2026-12-06T10:00:00Z",
                        "chest_cm": "102.0",
                        "waist_cm": "86.0",
                        "alteration_rate": 0.04,
                        "risk_logits": [11.0, -1.5, -2.5],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_ok, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                pipe_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(pipe_res["order_id"], "ORD-HTTP-1")

            req_bad = Request(
                f"http://127.0.0.1:{port}/api/tailor/route/assign",
                data=b"{bad-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req_bad, timeout=3)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_http_registry_mutation_and_stale_conflict(self) -> None:
        orch = TailorFitOrchestrator(
            db_path=self.db_path,
            config_dir=self.config_dir,
            sample_dir=self.sample_dir,
            export_dir=self.export_dir,
        )
        server = create_server(host="127.0.0.1", port=0, orchestrator=orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            mut_req = Request(
                f"http://127.0.0.1:{port}/api/tailor/registry/mutate",
                data=json.dumps(
                    {
                        "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                        "action": "TRIP",
                        "expected_rev": 1,
                        "actor": "http_guard",
                        "reason": "e2e_trip",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(mut_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                receipt = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(receipt["new_rev"], 2)

            stale_req = Request(
                f"http://127.0.0.1:{port}/api/tailor/registry/mutate",
                data=json.dumps(
                    {
                        "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                        "action": "ROLLOUT",
                        "expected_rev": 1,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(stale_req, timeout=3)
            self.assertEqual(ctx.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_http_snapshot_and_probe_endpoints(self) -> None:
        orch = TailorFitOrchestrator(
            db_path=self.db_path,
            config_dir=self.config_dir,
            sample_dir=self.sample_dir,
            export_dir=self.export_dir,
        )
        orch.run_demo_workflow()
        server = create_server(host="127.0.0.1", port=0, orchestrator=orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            snap_req = Request(
                f"http://127.0.0.1:{port}/api/tailor/ledger/snapshot",
                data=json.dumps({"filename": "http_export.json"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(snap_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                snap = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(snap["atomic_verified"])
                self.assertTrue(Path(snap["output_path"]).is_file())

            probe_req = Request(
                f"http://127.0.0.1:{port}/api/tailor/probe/audit",
                data=json.dumps({"num_requests": 200}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(probe_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                probe_res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(probe_res["passed"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_orchestrator_cache_invalidation_flow(self) -> None:
        orch = TailorFitOrchestrator(
            db_path=self.db_path,
            config_dir=self.config_dir,
            sample_dir=self.sample_dir,
            export_dir=self.export_dir,
        )
        old_hash = orch.active_config_hash()
        orch.assign_fitting_request(
            {
                "order_id": "ORD-FLOW-1",
                "fitter_id": "FTR-SH-019",
                "timestamp": "2026-12-06T12:00:00Z",
                "chest_cm": 100.0,
                "waist_cm": 85.0,
            }
        )
        receipt = orch.transition_experiment(
            {
                "exp_id": "EXP_SAVILE_ARMHOLE_V2",
                "action": "TRIP",
                "expected_rev": 1,
                "reason": "flow_test",
            }
        )
        self.assertNotEqual(receipt["new_config_hash"], old_hash)
        self.assertEqual(len(receipt["invalidated_caches"]), 3)


if __name__ == "__main__":
    unittest.main()
