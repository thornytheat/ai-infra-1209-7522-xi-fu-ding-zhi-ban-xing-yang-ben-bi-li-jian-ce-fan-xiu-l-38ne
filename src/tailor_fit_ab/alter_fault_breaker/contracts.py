"""Contracts for garment alteration circuit-breaker and OOD energy gating."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


class BreakerValidationError(ValueError):
    """Raised when circuit-breaker guardrail configs or inputs are invalid."""


@dataclass(frozen=True)
class BreakerGuardrailConfig:
    max_alteration_rate: float = 0.085
    max_helmholtz_energy: float = -2.5
    max_z_norm: float = 3.5
    temperature: float = 1.0
    baseline_block: str = "baseline_bespoke_block"
    config_hash: str = "seed"

    def validate(self) -> None:
        if not (0.0 <= self.max_alteration_rate <= 1.0):
            raise BreakerValidationError(
                f"max_alteration_rate must lie in [0, 1], got {self.max_alteration_rate}"
            )
        if self.temperature <= 0.0:
            raise BreakerValidationError(
                f"temperature must be positive, got {self.temperature}"
            )
        if self.max_z_norm <= 0.0:
            raise BreakerValidationError(
                f"max_z_norm must be positive, got {self.max_z_norm}"
            )
        if not self.baseline_block.strip():
            raise BreakerValidationError("baseline_block must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_alteration_rate": self.max_alteration_rate,
            "max_helmholtz_energy": self.max_helmholtz_energy,
            "max_z_norm": self.max_z_norm,
            "temperature": self.temperature,
            "baseline_block": self.baseline_block,
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class BreakerEvaluationRequest:
    order_id: str
    exp_id: str
    candidate_block: str
    alteration_rate: float
    risk_logits: tuple[float, ...]
    telemetry_z_norm: float = 0.0
    sample_count: int = 1
    observed_rev: int | None = None
    observed_config_hash: str | None = None

    def validate(self) -> None:
        if not self.order_id.strip():
            raise BreakerValidationError("order_id must be non-empty")
        if not self.exp_id.strip():
            raise BreakerValidationError("exp_id must be non-empty")
        if not self.candidate_block.strip():
            raise BreakerValidationError("candidate_block must be non-empty")
        if not (0.0 <= self.alteration_rate <= 1.0):
            raise BreakerValidationError(
                f"alteration_rate must lie in [0, 1], got {self.alteration_rate}"
            )
        if not self.risk_logits:
            raise BreakerValidationError("risk_logits must contain at least one value")


@dataclass(frozen=True)
class BreakerBatchVerdict:
    """Aggregate verdict for one whole alteration batch or the merge of its shards."""

    total_orders: int
    total_alterations_micro: int
    aggregate_alteration_rate: float
    ood_rejected_count: int
    max_free_energy: float | None
    max_abs_z_norm: float
    tripped: bool
    trip_reasons: tuple[str, ...]
    effective_block: str
    config_hash: str
    version_fenced: bool = False
    ignored_stale_orders: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_orders": self.total_orders,
            "total_alterations_micro": self.total_alterations_micro,
            "aggregate_alteration_rate": self.aggregate_alteration_rate,
            "ood_rejected_count": self.ood_rejected_count,
            "max_free_energy": self.max_free_energy,
            "max_abs_z_norm": self.max_abs_z_norm,
            "tripped": self.tripped,
            "trip_reasons": list(self.trip_reasons),
            "effective_block": self.effective_block,
            "config_hash": self.config_hash,
            "version_fenced": self.version_fenced,
            "ignored_stale_orders": self.ignored_stale_orders,
        }


@dataclass(frozen=True)
class BreakerOrderObservation:
    """One order (or weighted micro-batch) contributed to a batched breaker settlement."""

    order_id: str
    alteration_rate: float
    sample_count: int = 1
    risk_logits: tuple[float, ...] = ()
    telemetry_z_norm: float = 0.0
    observed_rev: int | None = None
    config_hash: str | None = None

    def validate(self) -> None:
        if not self.order_id.strip():
            raise BreakerValidationError("order_id must be non-empty")
        if not (0.0 <= self.alteration_rate <= 1.0):
            raise BreakerValidationError(
                f"alteration_rate must lie in [0, 1], got {self.alteration_rate}"
            )
        if self.sample_count < 0:
            raise BreakerValidationError(
                f"sample_count cannot be negative, got {self.sample_count}"
            )
        for item in self.risk_logits:
            if not math.isfinite(float(item)):
                raise BreakerValidationError(f"Non-finite logit encountered: {item!r}")
        if not math.isfinite(float(self.telemetry_z_norm)):
            raise BreakerValidationError("telemetry_z_norm must be finite")


@dataclass(frozen=True)
class BreakerCertificate:
    order_id: str
    exp_id: str
    tripped: bool
    trip_reasons: tuple[str, ...]
    effective_block: str
    fallback_block: str
    probabilities: tuple[float, ...]
    log_sum_exp: float
    helmholtz_free_energy: float
    ood_rejected: bool
    config_hash: str
    cache_hit: bool = False
    stale_fenced: bool = False
    observed_rev: int | None = None
    active_rev: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "exp_id": self.exp_id,
            "tripped": self.tripped,
            "trip_reasons": list(self.trip_reasons),
            "effective_block": self.effective_block,
            "fallback_block": self.fallback_block,
            "probabilities": list(self.probabilities),
            "log_sum_exp": self.log_sum_exp,
            "helmholtz_free_energy": self.helmholtz_free_energy,
            "ood_rejected": self.ood_rejected,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "stale_fenced": self.stale_fenced,
            "observed_rev": self.observed_rev,
            "active_rev": self.active_rev,
        }
