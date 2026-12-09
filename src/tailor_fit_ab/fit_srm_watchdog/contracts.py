"""Contracts for SRM traffic-ratio checking and Welford telemetry statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class SrmValidationError(ValueError):
    """Raised when SRM or Welford telemetry inputs violate numeric invariants."""


@dataclass(frozen=True)
class SrmBucketObservation:
    variant: str
    observed_count: int
    expected_ratio: float

    def validate(self) -> None:
        if not self.variant.strip():
            raise SrmValidationError("SRM bucket variant name must be non-empty")
        if self.observed_count < 0:
            raise SrmValidationError(
                f"Observed count for {self.variant} cannot be negative: {self.observed_count}"
            )
        if self.expected_ratio <= 0.0:
            raise SrmValidationError(
                f"Expected ratio for {self.variant} must be positive: {self.expected_ratio}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "observed_count": self.observed_count,
            "expected_ratio": self.expected_ratio,
        }


@dataclass(frozen=True)
class SrmVerdict:
    chi_square: float
    dof: int
    p_value: float
    alpha: float
    is_srm_alert: bool
    total_traffic: int
    bucket_deviations: dict[str, float]
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chi_square": self.chi_square,
            "dof": self.dof,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "is_srm_alert": self.is_srm_alert,
            "total_traffic": self.total_traffic,
            "bucket_deviations": dict(self.bucket_deviations),
            "status_code": self.status_code,
        }


@dataclass
class WelfordRunningState:
    count: int = 0
    mean: float = 0.0
    sum_sq_diff: float = 0.0
    min_val: float = float("inf")
    max_val: float = float("-inf")

    def update(self, value: float) -> None:
        self.count += 1
        delta_prev = value - self.mean
        self.mean += delta_prev / self.count
        delta_next = value - self.mean
        self.sum_sq_diff += delta_prev * delta_next
        if self.sum_sq_diff < 0.0:
            self.sum_sq_diff = 0.0
        if value < self.min_val:
            self.min_val = value
        if value > self.max_val:
            self.max_val = value

    def variance(self, sample_ddof: int = 0) -> float:
        denom = self.count - sample_ddof
        if denom <= 0:
            return 0.0
        return max(0.0, self.sum_sq_diff / denom)


@dataclass(frozen=True)
class TelemetrySummary:
    cohort_id: str
    count: int
    mean: float
    variance: float
    std_dev: float
    z_norm: float
    zero_variance_guarded: bool
    min_val: float
    max_val: float
    status_code: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "z_norm": self.z_norm,
            "zero_variance_guarded": self.zero_variance_guarded,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "status_code": self.status_code,
            "warnings": list(self.warnings),
        }
