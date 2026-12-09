"""Contracts and UTC half-open window logic for bespoke request routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence


ALLOWED_POSTURES = frozenset({"ERECT", "STANDARD", "STOOPED"})
ALLOWED_CUTS = frozenset({"SAVILE_ROW", "NEAPOLITAN", "MILANESE", "STRUCTURED_BRITISH"})
ALLOWED_CANVAS = frozenset({"FULL_CANVAS", "HALF_CANVAS", "UNCONSTRUCTED"})


class RequestValidationError(ValueError):
    """Raised when bespoke fitting request data violates schema contracts."""


@dataclass(frozen=True)
class FitMeasurement:
    chest_cm: float
    waist_cm: float
    drop_cm: float
    shoulder_slope_deg: float
    posture_code: str
    garment_cut: str
    canvas_grade: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chest_cm": self.chest_cm,
            "waist_cm": self.waist_cm,
            "drop_cm": self.drop_cm,
            "shoulder_slope_deg": self.shoulder_slope_deg,
            "posture_code": self.posture_code,
            "garment_cut": self.garment_cut,
            "canvas_grade": self.canvas_grade,
        }


@dataclass(frozen=True)
class FlightWindow:
    exp_id: str
    layer_id: str
    exclusivity_domain: str
    start_utc: str
    end_utc: str
    traffic_bps: int
    salt: str
    variants: tuple[str, ...]
    pattern_block: str = "BLK_STANDARD_BESPOKE"
    priority_rank: int = 50
    layer_weight: float = 0.5
    is_orthogonal: bool = True

    def start_epoch(self) -> int:
        return parse_utc_epoch(self.start_utc)

    def end_epoch(self) -> int:
        return parse_utc_epoch(self.end_utc)

    def validate_bounds(self) -> None:
        start_ep = self.start_epoch()
        end_ep = self.end_epoch()
        if end_ep <= start_ep:
            raise RequestValidationError(
                f"Flight {self.exp_id} has invalid half-open window: end <= start"
            )
        if not (0 <= self.traffic_bps <= 10000):
            raise RequestValidationError(
                f"Flight {self.exp_id} traffic_bps out of [0, 10000]: {self.traffic_bps}"
            )
        if not self.variants:
            raise RequestValidationError(f"Flight {self.exp_id} must declare at least one variant")


@dataclass(frozen=True)
class WindowOverlapIssue:
    scope_type: str
    scope_key: str
    exp_a: str
    exp_b: str
    overlap_start_utc: int
    overlap_end_utc: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_type": self.scope_type,
            "scope_key": self.scope_key,
            "exp_a": self.exp_a,
            "exp_b": self.exp_b,
            "overlap_start_utc": self.overlap_start_utc,
            "overlap_end_utc": self.overlap_end_utc,
        }


@dataclass(frozen=True)
class LayerBucketAssignment:
    exp_id: str
    layer_id: str
    exclusivity_domain: str
    bucket_slot: int
    allocated: bool
    variant: str
    pattern_block: str
    priority_rank: int
    layer_weight: float
    is_orthogonal: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "layer_id": self.layer_id,
            "exclusivity_domain": self.exclusivity_domain,
            "bucket_slot": self.bucket_slot,
            "allocated": self.allocated,
            "variant": self.variant,
            "pattern_block": self.pattern_block,
            "priority_rank": self.priority_rank,
            "layer_weight": self.layer_weight,
            "is_orthogonal": self.is_orthogonal,
        }


@dataclass(frozen=True)
class RoutingTicket:
    order_id: str
    fitter_id: str
    atelier_id: str
    request_utc_epoch: int
    measurement: FitMeasurement
    assignments: tuple[LayerBucketAssignment, ...]
    overlap_issues: tuple[WindowOverlapIssue, ...] = field(default_factory=tuple)
    sanitized_flags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "fitter_id": self.fitter_id,
            "atelier_id": self.atelier_id,
            "request_utc_epoch": self.request_utc_epoch,
            "measurement": self.measurement.to_dict(),
            "assignments": [item.to_dict() for item in self.assignments],
            "overlap_issues": [issue.to_dict() for issue in self.overlap_issues],
            "sanitized_flags": list(self.sanitized_flags),
        }


def parse_utc_epoch(ts_text: str) -> int:
    """Parse ISO-8601 timestamp with Z or explicit offset into UTC integer seconds."""
    cleaned = ts_text.strip().lstrip("\ufeff")
    if not cleaned:
        raise RequestValidationError("Empty timestamp cannot be parsed")
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise RequestValidationError(f"Invalid ISO-8601 timestamp: {ts_text!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def is_within_half_open(ts_epoch: int, start_epoch: int, end_epoch: int) -> bool:
    """Verify membership in UTC half-open interval [start_epoch, end_epoch)."""
    return start_epoch <= ts_epoch < end_epoch


def detect_flight_overlaps(windows: Sequence[FlightWindow]) -> list[WindowOverlapIssue]:
    """Detect pairwise half-open interval overlaps within same layer or exclusivity domain."""
    ordered = sorted(windows, key=lambda w: (w.layer_id, w.exclusivity_domain, w.exp_id))
    issues: list[WindowOverlapIssue] = []
    for idx in range(len(ordered)):
        left = ordered[idx]
        left.validate_bounds()
        l_start, l_end = left.start_epoch(), left.end_epoch()
        for jdx in range(idx + 1, len(ordered)):
            right = ordered[jdx]
            right.validate_bounds()
            if left.layer_id != right.layer_id and left.exclusivity_domain != right.exclusivity_domain:
                continue
            r_start, r_end = right.start_epoch(), right.end_epoch()
            ov_start = max(l_start, r_start)
            ov_end = min(l_end, r_end)
            if ov_start < ov_end:
                if left.exclusivity_domain == right.exclusivity_domain:
                    scope_type, scope_key = "exclusivity_domain", left.exclusivity_domain
                else:
                    scope_type, scope_key = "layer_id", left.layer_id
                issues.append(
                    WindowOverlapIssue(
                        scope_type=scope_type,
                        scope_key=scope_key,
                        exp_a=left.exp_id,
                        exp_b=right.exp_id,
                        overlap_start_utc=ov_start,
                        overlap_end_utc=ov_end,
                    )
                )
    return issues
