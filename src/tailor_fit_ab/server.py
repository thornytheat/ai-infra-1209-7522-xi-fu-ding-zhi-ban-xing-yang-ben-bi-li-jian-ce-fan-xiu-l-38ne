"""Standard-library ThreadingHTTPServer exposing tailor_fit_ab JSON endpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlparse

from tailor_fit_ab.bespoke_req_router.contracts import RequestValidationError
from tailor_fit_ab.block_ortho_matrix.contracts import MatrixArbitrationError
from tailor_fit_ab.block_ortho_matrix.service import build_candidates_from_dicts
from tailor_fit_ab.alter_fault_breaker.contracts import BreakerValidationError
from tailor_fit_ab.fit_srm_watchdog.contracts import SrmValidationError
from tailor_fit_ab.fit_srm_watchdog.service import build_observations_from_dicts
from tailor_fit_ab.pipeline import TailorFitOrchestrator
from tailor_fit_ab.suit_exp_registry.contracts import RegistryValidationError
from tailor_fit_ab.suit_rollback_adjudicator.contracts import RollbackAdjudicationError
from tailor_fit_ab.suit_wal_store import RevisionConflictError, StorageContractError
from tailor_fit_ab.tailor_ab_probe.contracts import ProbeSuiteConfig, ProbeValidationError
from tailor_fit_ab.tailor_uplift_eval.contracts import UpliftValidationError


ROUTE_CATALOG = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active config digest"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API endpoint directory"},
    {"method": "GET", "path": "/api/tailor/ledger/records", "summary": "List hash-chained ledger entries and integrity audit"},
    {"method": "POST", "path": "/api/tailor/route/assign", "summary": "Normalize measurements and compute orthogonal routing ticket"},
    {"method": "POST", "path": "/api/tailor/layers/arbitrate", "summary": "Arbitrate conflicting pattern-block candidates"},
    {"method": "POST", "path": "/api/tailor/srm/inspect", "summary": "Inspect SRM chi-square and Welford telemetry"},
    {"method": "POST", "path": "/api/tailor/breaker/evaluate", "summary": "Evaluate alteration rate and Helmholtz OOD breaker"},
    {"method": "POST", "path": "/api/tailor/breaker/batch", "summary": "Settle a whole alteration batch with voucher idempotency"},
    {"method": "POST", "path": "/api/tailor/uplift/score", "summary": "Score treatment vs control uplift and calibration"},
    {"method": "POST", "path": "/api/tailor/uplift/sharded", "summary": "Score chunked cohorts identically to the whole batch"},
    {"method": "POST", "path": "/api/tailor/rollback/adjudicate", "summary": "Adjudicate per-atelier block rollbacks with pooled-sample guards"},
    {"method": "POST", "path": "/api/tailor/registry/mutate", "summary": "Transition experiment state with WAL optimistic lock"},
    {"method": "POST", "path": "/api/tailor/ledger/snapshot", "summary": "Export atomic fsync + os.replace JSON ledger snapshot"},
    {"method": "POST", "path": "/api/tailor/probe/audit", "summary": "Run offline sensitivity, SRM calibration, and OOD probe"},
    {"method": "POST", "path": "/api/tailor/pipeline/run", "summary": "Run full routing + arbitration + breaker + ledger pipeline"},
)

VALIDATION_ERRORS = (
    RequestValidationError,
    MatrixArbitrationError,
    SrmValidationError,
    BreakerValidationError,
    UpliftValidationError,
    RegistryValidationError,
    ProbeValidationError,
    RollbackAdjudicationError,
    StorageContractError,
    KeyError,
    TypeError,
    ValueError,
)


def make_request_handler(orchestrator: TailorFitOrchestrator) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler bound to the shared TailorFitOrchestrator."""

    class TailorHttpHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length_hdr = self.headers.get("Content-Length")
            if length_hdr is None:
                return {}
            try:
                content_len = int(length_hdr)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if content_len < 0 or content_len > 2_097_152:
                raise ValueError(f"Unsupported Content-Length: {content_len}")
            raw_bytes = self.rfile.read(content_len)
            if not raw_bytes.strip():
                return {}
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            parsed_url = urlparse(self.path)
            path = parsed_url.path

            if path == "/healthz":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "healthy",
                        "service": "tailor_fit_ab",
                        "config_hash": orchestrator.active_config_hash(),
                        "degraded_storage": orchestrator.store.degraded_storage,
                    },
                )
                return

            if path == "/routes":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "service": "tailor_fit_ab",
                        "routes": list(ROUTE_CATALOG),
                    },
                )
                return

            if path == "/api/tailor/ledger/records":
                cfg_hash = orchestrator.active_config_hash()
                records = [rec.to_dict() for rec in orchestrator.ledger.list_records()]
                audit = orchestrator.ledger.verify_chain(config_hash=cfg_hash)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "config_hash": cfg_hash,
                        "chain_audit": audit.to_dict(),
                        "records": records,
                    },
                )
                return

            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "Route not found", "path": path},
            )

        def do_POST(self) -> None:
            parsed_url = urlparse(self.path)
            path = parsed_url.path

            try:
                body = self._read_json_body()
                handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
                    "/api/tailor/route/assign": lambda data: orchestrator.assign_fitting_request(data),
                    "/api/tailor/layers/arbitrate": self._handle_arbitrate,
                    "/api/tailor/srm/inspect": self._handle_srm_inspect,
                    "/api/tailor/breaker/evaluate": lambda data: orchestrator.evaluate_alteration_guard(data),
                    "/api/tailor/breaker/batch": lambda data: orchestrator.evaluate_alteration_batch(data),
                    "/api/tailor/uplift/score": self._handle_uplift,
                    "/api/tailor/uplift/sharded": self._handle_sharded_uplift,
                    "/api/tailor/rollback/adjudicate": lambda data: orchestrator.adjudicate_rollbacks(data),
                    "/api/tailor/registry/mutate": lambda data: orchestrator.transition_experiment(data),
                    "/api/tailor/ledger/snapshot": self._handle_snapshot,
                    "/api/tailor/probe/audit": self._handle_probe,
                    "/api/tailor/pipeline/run": lambda data: orchestrator.run_pipeline_for_request(data),
                }
                handler = handlers.get(path)
                if handler is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found", "path": path})
                    return
                result = handler(body)
                self._send_json(HTTPStatus.OK, result)
            except RevisionConflictError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": str(exc),
                        "code": "STALE_REVISION_CONFLICT",
                    },
                )
            except VALIDATION_ERRORS as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": str(exc),
                        "code": "INVALID_INPUT",
                        "error_type": type(exc).__name__,
                    },
                )

        def _handle_arbitrate(self, body: dict[str, Any]) -> dict[str, Any]:
            if "candidates" not in body:
                raise MatrixArbitrationError("Missing required field: candidates")
            cfg_hash = str(body.get("config_hash") or orchestrator.active_config_hash())
            cands = build_candidates_from_dicts(body["candidates"], config_hash=cfg_hash)
            return orchestrator.matrix.arbitrate(cands, config_hash=cfg_hash).to_dict()

        def _handle_srm_inspect(self, body: dict[str, Any]) -> dict[str, Any]:
            if "observations" not in body:
                raise SrmValidationError("Missing required field: observations")
            obs = build_observations_from_dicts(body["observations"])
            verdict = orchestrator.srm_watchdog.evaluate_srm(obs, alpha=body.get("alpha"))
            out: dict[str, Any] = {"srm": verdict.to_dict()}
            if "telemetry_series" in body:
                summary = orchestrator.srm_watchdog.summarize_telemetry(
                    cohort_id=str(body.get("cohort_id", "api_cohort")),
                    values=[float(v) for v in body["telemetry_series"]],
                    baseline_target=body.get("baseline_target"),
                )
                out["telemetry"] = summary.to_dict()
            return out

        def _handle_uplift(self, body: dict[str, Any]) -> dict[str, Any]:
            if "control" not in body or "treatment" not in body:
                raise UpliftValidationError("Missing required fields: control and treatment")
            return orchestrator.run_uplift_analysis(body["control"], body["treatment"])

        def _handle_sharded_uplift(self, body: dict[str, Any]) -> dict[str, Any]:
            if "control_shards" not in body or "treatment_shards" not in body:
                raise UpliftValidationError(
                    "Missing required fields: control_shards and treatment_shards"
                )
            return orchestrator.run_sharded_uplift(
                body["control_shards"], body["treatment_shards"]
            )

        def _handle_snapshot(self, body: dict[str, Any]) -> dict[str, Any]:
            filename = str(body.get("filename", "ledger_snapshot.json")).strip()
            if not filename or "/" in filename or "\\" in filename:
                raise ValueError("filename must be a simple file name")
            target = orchestrator.export_dir / filename
            receipt = orchestrator.ledger.export_atomic_json(
                target,
                config_hash=orchestrator.active_config_hash(),
            )
            return receipt.to_dict()

        def _handle_probe(self, body: dict[str, Any]) -> dict[str, Any]:
            cfg = ProbeSuiteConfig(
                num_requests=int(body.get("num_requests", 400)),
                temperature_grid=tuple(float(t) for t in body.get("temperature_grid", (0.5, 1.0, 2.0))),
                config_hash=orchestrator.active_config_hash(),
            )
            return orchestrator.probe.run_audit(cfg=cfg).to_dict()

    return TailorHttpHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    orchestrator: TailorFitOrchestrator | None = None,
) -> ThreadingHTTPServer:
    orch = orchestrator or TailorFitOrchestrator()
    handler_cls = make_request_handler(orch)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="tailor_fit_ab HTTP API server")
    parser.add_argument("--host", default=os.environ.get("TAILOR_FIT_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TAILOR_FIT_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("TAILOR_FIT_DB_PATH"))
    parser.add_argument("--config-dir", default=os.environ.get("TAILOR_FIT_CONFIG_DIR"))
    parser.add_argument("--sample-dir", default=os.environ.get("TAILOR_FIT_SAMPLE_DIR"))
    parser.add_argument("--export-dir", default=os.environ.get("TAILOR_FIT_EXPORT_DIR"))
    args = parser.parse_args(argv)

    orch = TailorFitOrchestrator(
        db_path=args.db_path,
        config_dir=args.config_dir,
        sample_dir=args.sample_dir,
        export_dir=args.export_dir,
    )
    server = create_server(host=args.host, port=args.port, orchestrator=orch)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
