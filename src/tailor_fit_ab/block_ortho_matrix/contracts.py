"""Contracts for orthogonal vs mutually exclusive block layer conflict arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class MatrixArbitrationError(ValueError):
    """Raised when candidate layer contracts are invalid."""


@dataclass(frozen=True)
class LayerCandidate:
    exp_id: str
    layer_id: str
    exclusivity_domain: str
    pattern_block: str
    priority_rank: int
    layer_weight: float
    is_orthogonal: bool
    config_hash: str = "seed"
    variant: str = "default"

    def validate(self) -> None:
        if not self.exp_id.strip():
            raise MatrixArbitrationError("Candidate exp_id must be non-empty")
        if not self.layer_id.strip():
            raise MatrixArbitrationError(f"Candidate {self.exp_id} layer_id must be non-empty")
        if not self.exclusivity_domain.strip():
            raise MatrixArbitrationError(
                f"Candidate {self.exp_id} exclusivity_domain must be non-empty"
            )
        if not self.pattern_block.strip():
            raise MatrixArbitrationError(
                f"Candidate {self.exp_id} pattern_block must be non-empty"
            )
        if self.layer_weight < 0.0:
            raise MatrixArbitrationError(
                f"Candidate {self.exp_id} layer_weight must be non-negative: {self.layer_weight}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "layer_id": self.layer_id,
            "exclusivity_domain": self.exclusivity_domain,
            "pattern_block": self.pattern_block,
            "priority_rank": self.priority_rank,
            "layer_weight": self.layer_weight,
            "is_orthogonal": self.is_orthogonal,
            "config_hash": self.config_hash,
            "variant": self.variant,
        }


@dataclass(frozen=True)
class ArbitrationConflict:
    scope_kind: str
    scope_key: str
    winner_exp_id: str
    winner_block: str
    suppressed_exp_ids: tuple[str, ...]
    arbitration_rule: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_kind": self.scope_kind,
            "scope_key": self.scope_key,
            "winner_exp_id": self.winner_exp_id,
            "winner_block": self.winner_block,
            "suppressed_exp_ids": list(self.suppressed_exp_ids),
            "arbitration_rule": self.arbitration_rule,
        }


@dataclass(frozen=True)
class MatrixDecision:
    selected_candidates: tuple[LayerCandidate, ...]
    conflicts: tuple[ArbitrationConflict, ...]
    order_invariant_digest: str
    config_hash: str
    cache_hit: bool = False
    orthogonal_layer_count: int = 0
    mutex_domain_count: int = 0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_candidates": [cand.to_dict() for cand in self.selected_candidates],
            "conflicts": [conf.to_dict() for conf in self.conflicts],
            "order_invariant_digest": self.order_invariant_digest,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "orthogonal_layer_count": self.orthogonal_layer_count,
            "mutex_domain_count": self.mutex_domain_count,
            "warnings": list(self.warnings),
        }
