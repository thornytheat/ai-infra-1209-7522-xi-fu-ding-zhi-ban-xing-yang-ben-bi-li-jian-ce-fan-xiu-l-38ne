"""Deterministic bespoke fitting request normalization and salted orthogonal routing."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Sequence

from tailor_fit_ab.bespoke_req_router.contracts import (
    ALLOWED_CANVAS,
    ALLOWED_CUTS,
    ALLOWED_POSTURES,
    FitMeasurement,
    FlightWindow,
    LayerBucketAssignment,
    RequestValidationError,
    RoutingTicket,
    detect_flight_overlaps,
    is_within_half_open,
    parse_utc_epoch,
)

ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060]")
NUMERIC_EXTRACT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
UNIT_SUFFIX_RE = re.compile(r"(?:cm|deg|°|度)\s*$", re.IGNORECASE)


def scrub_tailor_text(raw: Any) -> tuple[str, list[str]]:
    """Strip BOM, zero-width glyphs, and NFKC full-width punctuation from request strings."""
    if not isinstance(raw, str):
        raw = str(raw)
    flags: list[str] = []
    if "\ufeff" in raw:
        flags.append("STRIPPED_BOM")
    if ZERO_WIDTH_RE.search(raw):
        flags.append("STRIPPED_ZERO_WIDTH")
    cleaned = ZERO_WIDTH_RE.sub("", raw)
    normalized = unicodedata.normalize("NFKC", cleaned).strip()
    if normalized != cleaned.strip():
        flags.append("NFKC_NORMALIZED")
    return normalized, flags


def _parse_numeric_field(raw: Any, field_name: str, low: float, high: float, flags: list[str]) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
    else:
        text, text_flags = scrub_tailor_text(raw)
        flags.extend(text_flags)
        text_no_unit = UNIT_SUFFIX_RE.sub("", text).strip()
        match = NUMERIC_EXTRACT_RE.match(text_no_unit)
        if not match:
            raise RequestValidationError(f"Cannot parse numeric measurement {field_name}: {raw!r}")
        val = float(match.group(0))
    if val < low or val > high:
        raise RequestValidationError(
            f"Measurement {field_name}={val} out of allowed bounds [{low}, {high}]"
        )
    return round(val, 3)


def parse_fit_measurement(payload: dict[str, Any]) -> tuple[FitMeasurement, list[str]]:
    """Parse and validate chest, waist, drop, and shoulder slope measurements."""
    if not isinstance(payload, dict):
        raise RequestValidationError("Measurement payload must be a JSON object")
    flags: list[str] = []
    for req_key in ("chest_cm", "waist_cm"):
        if req_key not in payload:
            raise RequestValidationError(f"Missing required measurement field: {req_key}")

    chest_cm = _parse_numeric_field(payload["chest_cm"], "chest_cm", 70.0, 160.0, flags)
    waist_cm = _parse_numeric_field(payload["waist_cm"], "waist_cm", 55.0, 150.0, flags)
    slope_raw = payload.get("shoulder_slope_deg", 2.0)
    shoulder_slope_deg = _parse_numeric_field(slope_raw, "shoulder_slope_deg", -10.0, 12.0, flags)
    drop_cm = round(chest_cm - waist_cm, 2)

    posture_raw, p_flags = scrub_tailor_text(payload.get("posture_code", "STANDARD"))
    flags.extend(p_flags)
    posture_code = posture_raw.upper()
    if posture_code not in ALLOWED_POSTURES:
        raise RequestValidationError(f"Unsupported posture_code: {posture_code!r}")

    cut_raw, c_flags = scrub_tailor_text(payload.get("garment_cut", "SAVILE_ROW"))
    flags.extend(c_flags)
    garment_cut = cut_raw.upper()
    if garment_cut not in ALLOWED_CUTS:
        raise RequestValidationError(f"Unsupported garment_cut: {garment_cut!r}")

    canvas_raw, cv_flags = scrub_tailor_text(payload.get("canvas_grade", "FULL_CANVAS"))
    flags.extend(cv_flags)
    canvas_grade = canvas_raw.upper()
    if canvas_grade not in ALLOWED_CANVAS:
        raise RequestValidationError(f"Unsupported canvas_grade: {canvas_grade!r}")

    dedup_flags = list(dict.fromkeys(flags))
    return (
        FitMeasurement(
            chest_cm=chest_cm,
            waist_cm=waist_cm,
            drop_cm=drop_cm,
            shoulder_slope_deg=shoulder_slope_deg,
            posture_code=posture_code,
            garment_cut=garment_cut,
            canvas_grade=canvas_grade,
        ),
        dedup_flags,
    )


def sha256_bucket(entity_key: str, layer_salt: str, modulo: int = 10000) -> int:
    """Compute deterministic salted SHA-256 bucket index in [0, modulo)."""
    if modulo <= 0:
        raise RequestValidationError(f"Modulo must be positive, got {modulo}")
    token = f"{layer_salt}::{entity_key}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:8], "big") % modulo


def build_flight_windows(raw_layers: Sequence[dict[str, Any]]) -> list[FlightWindow]:
    """Construct validated FlightWindow records from configuration dictionaries."""
    windows: list[FlightWindow] = []
    for item in raw_layers:
        win = FlightWindow(
            exp_id=str(item["exp_id"]),
            layer_id=str(item["layer_id"]),
            exclusivity_domain=str(item["exclusivity_domain"]),
            start_utc=str(item["start_utc"]),
            end_utc=str(item["end_utc"]),
            traffic_bps=int(item["traffic_bps"]),
            salt=str(item["salt"]),
            variants=tuple(str(v) for v in item["variants"]),
            pattern_block=str(item.get("pattern_block", "BLK_STANDARD_BESPOKE")),
            priority_rank=int(item.get("priority_rank", 50)),
            layer_weight=float(item.get("layer_weight", 0.5)),
            is_orthogonal=bool(item.get("is_orthogonal", True)),
        )
        win.validate_bounds()
        windows.append(win)
    return windows


class BespokeRequestRouter:
    """Deterministic salted router over orthogonal and mutually exclusive tailoring layers."""

    def __init__(self, modulo: int = 10000) -> None:
        if modulo <= 0:
            raise RequestValidationError("Bucket modulo must be positive")
        self.modulo = modulo

    def route_request(
        self,
        raw_req: dict[str, Any],
        flights: Sequence[FlightWindow],
    ) -> RoutingTicket:
        if not isinstance(raw_req, dict):
            raise RequestValidationError("Request body must be a JSON object")

        order_raw = raw_req.get("order_id", "")
        fitter_raw = raw_req.get("fitter_id", "")
        atelier_raw = raw_req.get("atelier_id", "ATELIER_DEFAULT")
        ts_raw = raw_req.get("timestamp", "")

        order_id, f1 = scrub_tailor_text(order_raw)
        fitter_id, f2 = scrub_tailor_text(fitter_raw)
        atelier_id, f3 = scrub_tailor_text(atelier_raw)
        ts_clean, f4 = scrub_tailor_text(ts_raw)
        if not order_id or not fitter_id:
            raise RequestValidationError("Both order_id and fitter_id must be non-empty")

        req_epoch = parse_utc_epoch(ts_clean)
        measurement, m_flags = parse_fit_measurement(raw_req)
        all_flags = tuple(dict.fromkeys([*f1, *f2, *f3, *f4, *m_flags]))

        overlaps = detect_flight_overlaps(flights)
        entity_key = f"{fitter_id}:{order_id}"
        assignments: list[LayerBucketAssignment] = []

        for flight in sorted(flights, key=lambda w: (w.layer_id, w.exp_id)):
            start_ep = flight.start_epoch()
            end_ep = flight.end_epoch()
            if not is_within_half_open(req_epoch, start_ep, end_ep):
                continue

            slot = sha256_bucket(entity_key, flight.salt, self.modulo)
            threshold = int((flight.traffic_bps / 10000.0) * self.modulo)
            allocated = slot < threshold
            if allocated and len(flight.variants) > 1:
                variant_idx = 1 + (slot % (len(flight.variants) - 1))
                variant = flight.variants[variant_idx]
            else:
                variant = flight.variants[0]

            assignments.append(
                LayerBucketAssignment(
                    exp_id=flight.exp_id,
                    layer_id=flight.layer_id,
                    exclusivity_domain=flight.exclusivity_domain,
                    bucket_slot=slot,
                    allocated=allocated,
                    variant=variant,
                    pattern_block=flight.pattern_block if allocated else "baseline_bespoke_block",
                    priority_rank=flight.priority_rank,
                    layer_weight=flight.layer_weight,
                    is_orthogonal=flight.is_orthogonal,
                )
            )

        return RoutingTicket(
            order_id=order_id,
            fitter_id=fitter_id,
            atelier_id=atelier_id,
            request_utc_epoch=req_epoch,
            measurement=measurement,
            assignments=tuple(assignments),
            overlap_issues=tuple(overlaps),
            sanitized_flags=all_flags,
        )
