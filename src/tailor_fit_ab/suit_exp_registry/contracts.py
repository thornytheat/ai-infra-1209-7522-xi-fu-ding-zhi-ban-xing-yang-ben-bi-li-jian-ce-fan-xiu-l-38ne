"""Contracts for SQLite WAL optimistic-lock experiment registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ALLOWED_TRANSITIONS = frozenset({"ROLLOUT", "TRIP", "ROLLBACK", "UPDATE_GUARDRAIL"})


class RegistryValidationError(ValueError):
    """Raised when experiment transition commands fail contract validation."""


@dataclass(frozen=True)
class ExperimentRecord:
    exp_id: str
    layer_id: str
    exclusivity_domain: str
    status: str
    rev_no: int
    config_hash: str
    active_block: str
    guardrail_cap: float
    updated_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "layer_id": self.layer_id,
            "exclusivity_domain": self.exclusivity_domain,
            "status": self.status,
            "rev_no": self.rev_no,
            "config_hash": self.config_hash,
            "active_block": self.active_block,
            "guardrail_cap": self.guardrail_cap,
            "updated_utc": self.updated_utc,
        }


@dataclass(frozen=True)
class TransitionCommand:
    exp_id: str
    action: str
    expected_rev: int
    actor: str = "tailor_ops"
    reason: str = "routine_transition"
    target_block: str | None = None
    guardrail_cap: float | None = None

    def validate(self) -> None:
        if not self.exp_id.strip():
            raise RegistryValidationError("exp_id must be non-empty")
        act = self.action.upper()
        if act not in ALLOWED_TRANSITIONS:
            raise RegistryValidationError(f"Unsupported transition action: {self.action!r}")
        if self.expected_rev < 1:
            raise RegistryValidationError(
                f"expected_rev must be >= 1, got {self.expected_rev}"
            )
        if not self.actor.strip():
            raise RegistryValidationError("actor must be non-empty")
        if self.guardrail_cap is not None and not (0.0 <= self.guardrail_cap <= 1.0):
            raise RegistryValidationError(
                f"guardrail_cap must lie in [0, 1], got {self.guardrail_cap}"
            )


@dataclass(frozen=True)
class TransitionReceipt:
    exp_id: str
    action: str
    previous_status: str
    new_status: str
    previous_rev: int
    new_rev: int
    previous_config_hash: str
    new_config_hash: str
    active_block: str
    guardrail_cap: float
    invalidated_caches: tuple[str, ...]
    degraded_storage: bool
    fallback_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "action": self.action,
            "previous_status": self.previous_status,
            "new_status": self.new_status,
            "previous_rev": self.previous_rev,
            "new_rev": self.new_rev,
            "previous_config_hash": self.previous_config_hash,
            "new_config_hash": self.new_config_hash,
            "active_block": self.active_block,
            "guardrail_cap": self.guardrail_cap,
            "invalidated_caches": list(self.invalidated_caches),
            "degraded_storage": self.degraded_storage,
            "fallback_reason": self.fallback_reason,
        }
