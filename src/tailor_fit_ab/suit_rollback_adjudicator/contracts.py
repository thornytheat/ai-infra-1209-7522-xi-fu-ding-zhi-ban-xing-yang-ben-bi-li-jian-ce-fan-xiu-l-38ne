"""Contracts for per-atelier pattern-block rollback adjudication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class RollbackAdjudicationError(ValueError):
    """Raised when atelier rollback evidence or policy is invalid."""


@dataclass(frozen=True)
class AtelierCohortEvidence:
    """Local (and optionally borrowed) cohort counters for one atelier + block."""

    atelier_id: str
    exp_id: str
    block_id: str
    control_orders: int
    control_alterations: int
    treatment_orders: int
    treatment_alterations: int
    treatment_fit_successes: int = 0
    control_fit_successes: int = 0
    observed_rev: int | None = None
    config_hash: str | None = None
    # Aggregate from other stores, offered only as corroboration (never a waiver).
    borrowed_orders: int = 0
    borrowed_alterations: int = 0
    borrowed_source_count: int = 0

    def validate(self) -> None:
        if not self.atelier_id.strip():
            raise RollbackAdjudicationError("atelier_id must be non-empty")
        if not self.exp_id.strip():
            raise RollbackAdjudicationError("exp_id must be non-empty")
        if not self.block_id.strip():
            raise RollbackAdjudicationError("block_id must be non-empty")
        for field_name, value in (
            ("control_orders", self.control_orders),
            ("control_alterations", self.control_alterations),
            ("treatment_orders", self.treatment_orders),
            ("treatment_alterations", self.treatment_alterations),
            ("treatment_fit_successes", self.treatment_fit_successes),
            ("control_fit_successes", self.control_fit_successes),
            ("borrowed_orders", self.borrowed_orders),
            ("borrowed_alterations", self.borrowed_alterations),
            ("borrowed_source_count", self.borrowed_source_count),
        ):
            if value < 0:
                raise RollbackAdjudicationError(f"{field_name} cannot be negative")
        if self.control_alterations > self.control_orders:
            raise RollbackAdjudicationError("control_alterations exceed control_orders")
        if self.treatment_alterations > self.treatment_orders:
            raise RollbackAdjudicationError(
                "treatment_alterations exceed treatment_orders"
            )
        if self.treatment_fit_successes > self.treatment_orders:
            raise RollbackAdjudicationError(
                "treatment_fit_successes exceed treatment_orders"
            )
        if self.borrowed_alterations > self.borrowed_orders:
            raise RollbackAdjudicationError(
                "borrowed_alterations exceed borrowed_orders"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "atelier_id": self.atelier_id,
            "exp_id": self.exp_id,
            "block_id": self.block_id,
            "control_orders": self.control_orders,
            "control_alterations": self.control_alterations,
            "treatment_orders": self.treatment_orders,
            "treatment_alterations": self.treatment_alterations,
            "treatment_fit_successes": self.treatment_fit_successes,
            "control_fit_successes": self.control_fit_successes,
            "observed_rev": self.observed_rev,
            "config_hash": self.config_hash,
            "borrowed_orders": self.borrowed_orders,
            "borrowed_alterations": self.borrowed_alterations,
            "borrowed_source_count": self.borrowed_source_count,
        }


@dataclass(frozen=True)
class AtelierRollbackDecision:
    atelier_id: str
    exp_id: str
    block_id: str
    decision: str
    reasons: tuple[str, ...]
    local_alteration_rate: float
    pooled_alteration_rate: float
    control_orders: int
    treatment_orders: int
    sample_sufficient: bool
    borrowed_samples_used: bool
    effective_block: str
    stale_fenced: bool = False
    observed_rev: int | None = None
    active_rev: int | None = None

    @property
    def should_rollback(self) -> bool:
        return self.decision == "ROLLBACK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "atelier_id": self.atelier_id,
            "exp_id": self.exp_id,
            "block_id": self.block_id,
            "decision": self.decision,
            "should_rollback": self.should_rollback,
            "reasons": list(self.reasons),
            "local_alteration_rate": self.local_alteration_rate,
            "pooled_alteration_rate": self.pooled_alteration_rate,
            "control_orders": self.control_orders,
            "treatment_orders": self.treatment_orders,
            "sample_sufficient": self.sample_sufficient,
            "borrowed_samples_used": self.borrowed_samples_used,
            "effective_block": self.effective_block,
            "stale_fenced": self.stale_fenced,
            "observed_rev": self.observed_rev,
            "active_rev": self.active_rev,
        }


@dataclass(frozen=True)
class RollbackAdjudicationReport:
    decisions: tuple[AtelierRollbackDecision, ...]
    rollback_ateliers: tuple[str, ...]
    continue_ateliers: tuple[str, ...]
    stale_fenced_ateliers: tuple[str, ...]
    policy: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "rollback_ateliers": list(self.rollback_ateliers),
            "continue_ateliers": list(self.continue_ateliers),
            "stale_fenced_ateliers": list(self.stale_fenced_ateliers),
            "policy": dict(self.policy),
            "warnings": list(self.warnings),
        }
