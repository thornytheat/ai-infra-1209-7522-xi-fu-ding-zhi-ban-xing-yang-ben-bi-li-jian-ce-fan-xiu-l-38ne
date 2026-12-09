"""Structured JSON CLI entrypoint for tailor_fit_ab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from tailor_fit_ab.pipeline import TailorFitOrchestrator, load_json_resource


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tailor_fit_ab.cli",
        description="Bespoke suit pattern orthogonal A/B routing and alteration breaker CLI",
    )
    parser.add_argument("--db-path", help="SQLite WAL store path")
    parser.add_argument("--config-dir", help="Configuration directory path")
    parser.add_argument("--sample-dir", help="Sample data directory path")
    parser.add_argument("--export-dir", help="Atomic export directory path")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run full healthy end-to-end bespoke A/B workflow")
    sub.add_parser("degraded", help="Run degraded, skewed, OOD, and empty-cohort edge workflow")

    assign_p = sub.add_parser("assign", help="Assign orthogonal/mutex pattern blocks for a fitting order")
    assign_p.add_argument("--input-json", help="Path to JSON fitting request")
    assign_p.add_argument("--order-id", default="ORD-CLI-2026-01")
    assign_p.add_argument("--fitter-id", default="FTR-SH-019")
    assign_p.add_argument("--atelier-id", default="ATELIER_BUND_01")
    assign_p.add_argument("--timestamp", default="2026-12-06T10:30:00Z")
    assign_p.add_argument("--chest-cm", default="102.0")
    assign_p.add_argument("--waist-cm", default="86.0")
    assign_p.add_argument("--shoulder-slope", default="2.4")
    assign_p.add_argument("--posture", default="STANDARD")
    assign_p.add_argument("--cut", default="SAVILE_ROW")
    assign_p.add_argument("--canvas", default="FULL_CANVAS")

    brk_p = sub.add_parser("breaker", help="Evaluate alteration guardrail and OOD free-energy breaker")
    brk_p.add_argument("--input-json", help="Path to JSON breaker evaluation payload")
    brk_p.add_argument("--order-id", default="ORD-CLI-2026-01")
    brk_p.add_argument("--exp-id", default="EXP_SAVILE_ARMHOLE_V2")
    brk_p.add_argument("--candidate-block", default="BLK_HIGH_ARMHOLE_SLIM")
    brk_p.add_argument("--alteration-rate", type=float, default=0.045)
    brk_p.add_argument("--logits", default="10.5,-1.5,-2.5", help="Comma-separated risk logits")
    brk_p.add_argument("--z-norm", type=float, default=0.25)

    eval_p = sub.add_parser("eval", help="Evaluate treatment vs control uplift and calibration")
    eval_p.add_argument("--input-json", help="Path to JSON uplift cohort payload")
    eval_p.add_argument("--cohort-key", default="healthy", choices=["healthy", "empty_treatment", "all_negative"])

    batch_p = sub.add_parser("breaker-batch", help="Settle a whole alteration batch (voucher-idempotent retries)")
    batch_p.add_argument("--input-json", help="Path to JSON batched breaker payload")
    batch_p.add_argument("--batch-id", default="CLI-BATCH-001")
    batch_p.add_argument("--voucher", help="Idempotency voucher reused across timed-out retries")
    batch_p.add_argument("--exp-id", default="EXP_SAVILE_ARMHOLE_V2")
    batch_p.add_argument("--candidate-block", default="BLK_HIGH_ARMHOLE_SLIM")

    shard_p = sub.add_parser("uplift-sharded", help="Score chunked cohorts identically to the whole batch")
    shard_p.add_argument("--input-json", help="Path to JSON payload with control_shards/treatment_shards")

    adj_p = sub.add_parser("adjudicate", help="Decide which atelier pattern blocks roll back")
    adj_p.add_argument("--input-json", help="Path to JSON atelier evidence payload")

    return parser


def _parse_logits_csv(text: str) -> list[float]:
    parts = [seg.strip() for seg in text.split(",") if seg.strip()]
    if not parts:
        raise ValueError("logits string must contain at least one float")
    return [float(seg) for seg in parts]


def _execute_command(args: argparse.Namespace) -> dict[str, Any]:
    orch = TailorFitOrchestrator(
        db_path=args.db_path,
        config_dir=args.config_dir,
        sample_dir=args.sample_dir,
        export_dir=args.export_dir,
    )

    if args.command == "demo":
        return orch.run_demo_workflow()

    if args.command == "degraded":
        return orch.run_degraded_workflow()

    if args.command == "assign":
        if args.input_json:
            payload = load_json_resource(Path(args.input_json))
        else:
            payload = {
                "order_id": args.order_id,
                "fitter_id": args.fitter_id,
                "atelier_id": args.atelier_id,
                "timestamp": args.timestamp,
                "chest_cm": args.chest_cm,
                "waist_cm": args.waist_cm,
                "shoulder_slope_deg": args.shoulder_slope,
                "posture_code": args.posture,
                "garment_cut": args.cut,
                "canvas_grade": args.canvas,
            }
        return orch.assign_fitting_request(payload)

    if args.command == "breaker":
        if args.input_json:
            payload = load_json_resource(Path(args.input_json))
        else:
            payload = {
                "order_id": args.order_id,
                "exp_id": args.exp_id,
                "candidate_block": args.candidate_block,
                "alteration_rate": args.alteration_rate,
                "risk_logits": _parse_logits_csv(args.logits),
                "telemetry_z_norm": args.z_norm,
            }
        return orch.evaluate_alteration_guard(payload)

    if args.command == "eval":
        if args.input_json:
            doc = load_json_resource(Path(args.input_json))
            control_dict = doc["control"]
            treatment_dict = doc["treatment"]
        else:
            telemetry = load_json_resource(orch.sample_dir / "alteration_telemetry_dirty.json")
            pair = telemetry["uplift_cohorts"][args.cohort_key]
            control_dict = pair["control"]
            treatment_dict = pair["treatment"]
        return orch.run_uplift_analysis(control_dict, treatment_dict)

    if args.command == "breaker-batch":
        if args.input_json:
            payload = load_json_resource(Path(args.input_json))
            payload.setdefault("batch_id", args.batch_id)
            payload.setdefault("exp_id", args.exp_id)
            payload.setdefault("candidate_block", args.candidate_block)
            if args.voucher:
                payload.setdefault("voucher", args.voucher)
        else:
            payload = {
                "batch_id": args.batch_id,
                "voucher": args.voucher,
                "exp_id": args.exp_id,
                "candidate_block": args.candidate_block,
                "observations": [
                    {"order_id": "ORD-BATCH-1", "alteration_rate": 0.042},
                    {"order_id": "ORD-BATCH-2", "alteration_rate": 0.038},
                ],
            }
        return orch.evaluate_alteration_batch(payload)

    if args.command == "uplift-sharded":
        if not args.input_json:
            raise ValueError("uplift-sharded requires --input-json")
        doc = load_json_resource(Path(args.input_json))
        return orch.run_sharded_uplift(doc["control_shards"], doc["treatment_shards"])

    if args.command == "adjudicate":
        if not args.input_json:
            raise ValueError("adjudicate requires --input-json")
        return orch.adjudicate_rollbacks(load_json_resource(Path(args.input_json)))

    raise ValueError(f"Unsupported CLI command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        output = _execute_command(args)
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        err_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        print(json.dumps(err_payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
