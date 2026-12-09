"""Contracts for offline sensitivity, SRM calibration, and OOD probe."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ProbeValidationError(ValueError):
    """Raised when offline probe configuration is invalid."""


@dataclass(frozen=True)
class ProbeSuiteConfig:
    num_requests: int = 400
    temperature_grid: tuple[float, ...] = (0.5, 1.0, 2.0)
    ood_logits_samples: tuple[tuple[float, ...], ...] = (
        (0.1, -0.05, 0.02),
        (-6.0, -7.2, -6.5),
        (-12.0, -12.1, -12.2),
    )
    seed_prefix: str = "PROBE_FTR"
    layer_salt: str = "probe_salt_2026"
    max_helmholtz_energy: float = -2.5
    config_hash: str = "seed"

    def validate(self) -> None:
        if self.num_requests < 20:
            raise ProbeValidationError(f"num_requests must be >= 20, got {self.num_requests}")
        if not self.temperature_grid:
            raise ProbeValidationError("temperature_grid must not be empty")
        for temp in self.temperature_grid:
            if temp <= 0.0:
                raise ProbeValidationError(f"temperature must be positive, got {temp}")
        if not self.ood_logits_samples:
            raise ProbeValidationError("ood_logits_samples must not be empty")


@dataclass(frozen=True)
class TemperatureProbePoint:
    temperature: float
    ood_rejected_count: int
    total_ood_samples: int
    rejection_rate: float
    mean_free_energy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "ood_rejected_count": self.ood_rejected_count,
            "total_ood_samples": self.total_ood_samples,
            "rejection_rate": self.rejection_rate,
            "mean_free_energy": self.mean_free_energy,
        }


@dataclass(frozen=True)
class ProbeAuditReport:
    bucket_chi_square: float
    bucket_p_value: float
    bucket_uniform_ok: bool
    permutation_invariant: bool
    ood_rejection_rate: float
    extreme_logit_max_err: float
    temperature_sweep: tuple[TemperatureProbePoint, ...]
    passed: bool
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_chi_square": self.bucket_chi_square,
            "bucket_p_value": self.bucket_p_value,
            "bucket_uniform_ok": self.bucket_uniform_ok,
            "permutation_invariant": self.permutation_invariant,
            "ood_rejection_rate": self.ood_rejection_rate,
            "extreme_logit_max_err": self.extreme_logit_max_err,
            "temperature_sweep": [pt.to_dict() for pt in self.temperature_sweep],
            "passed": self.passed,
            "notes": list(self.notes),
        }
