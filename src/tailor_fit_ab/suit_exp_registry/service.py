"""Experiment registry service enforcing WAL optimistic locks and cache invalidation."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol, Sequence

from tailor_fit_ab.alter_fault_breaker.service import AlterFaultBreaker
from tailor_fit_ab.bespoke_ab_ledger.service import BespokeAbLedger
from tailor_fit_ab.block_ortho_matrix.service import BlockOrthoMatrix
from tailor_fit_ab.suit_exp_registry.contracts import (
    ExperimentRecord,
    RegistryValidationError,
    TransitionCommand,
    TransitionReceipt,
)
from tailor_fit_ab.suit_wal_store import SuitWalStore


class CacheInvalidatable(Protocol):
    def invalidate_cache(self, new_config_hash: str | None = None) -> int: ...


class SuitExpRegistry:
    """Manages experiment lifecycle transitions and broadcasts config_hash invalidation."""

    def __init__(
        self,
        store: SuitWalStore,
        matrix_service: BlockOrthoMatrix | None = None,
        breaker_service: AlterFaultBreaker | None = None,
        ledger_service: BespokeAbLedger | None = None,
        baseline_block: str = "baseline_bespoke_block",
    ) -> None:
        self.store = store
        self.matrix_service = matrix_service
        self.breaker_service = breaker_service
        self.ledger_service = ledger_service
        self.baseline_block = baseline_block

    def seed_catalog(self, layers: Sequence[dict[str, Any]], initial_hash: str | None = None) -> str:
        if initial_hash is None:
            canonical = json.dumps(
                sorted(
                    (
                        str(item["exp_id"]),
                        str(item["layer_id"]),
                        str(item["pattern_block"]),
                        int(item.get("priority_rank", 50)),
                    )
                    for item in layers
                ),
                sort_keys=True,
            )
            initial_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        self.store.seed_experiments(layers, initial_hash)
        return self.store.get_global_config_hash()

    def current_config_hash(self) -> str:
        return self.store.get_global_config_hash()

    def get_experiment(self, exp_id: str) -> ExperimentRecord | None:
        row = self.store.get_experiment(exp_id)
        if row is None:
            return None
        return ExperimentRecord(
            exp_id=str(row["exp_id"]),
            layer_id=str(row["layer_id"]),
            exclusivity_domain=str(row["exclusivity_domain"]),
            status=str(row["status"]),
            rev_no=int(row["rev_no"]),
            config_hash=str(row["config_hash"]),
            active_block=str(row["active_block"]),
            guardrail_cap=float(row["guardrail_cap"]),
            updated_utc=str(row["updated_utc"]),
        )

    def list_experiments(self) -> list[ExperimentRecord]:
        return [
            ExperimentRecord(
                exp_id=str(row["exp_id"]),
                layer_id=str(row["layer_id"]),
                exclusivity_domain=str(row["exclusivity_domain"]),
                status=str(row["status"]),
                rev_no=int(row["rev_no"]),
                config_hash=str(row["config_hash"]),
                active_block=str(row["active_block"]),
                guardrail_cap=float(row["guardrail_cap"]),
                updated_utc=str(row["updated_utc"]),
            )
            for row in self.store.list_experiments()
        ]

    def _resolve_next_state(
        self,
        current: ExperimentRecord,
        cmd: TransitionCommand,
    ) -> tuple[str, str]:
        action = cmd.action.upper()
        if action == "ROLLOUT":
            next_block = cmd.target_block or current.active_block
            return "ACTIVE", next_block
        if action == "TRIP":
            next_block = cmd.target_block or self.baseline_block
            return "TRIPPED", next_block
        if action == "ROLLBACK":
            next_block = cmd.target_block or self.baseline_block
            return "ROLLED_BACK", next_block
        if action == "UPDATE_GUARDRAIL":
            if cmd.guardrail_cap is None:
                raise RegistryValidationError("UPDATE_GUARDRAIL requires guardrail_cap")
            next_block = cmd.target_block or current.active_block
            return current.status, next_block
        raise RegistryValidationError(f"Unsupported transition action: {cmd.action}")

    def _broadcast_invalidation(self, new_config_hash: str) -> tuple[str, ...]:
        invalidated: list[str] = []
        targets: list[tuple[str, CacheInvalidatable | None]] = [
            ("block_ortho_matrix", self.matrix_service),
            ("alter_fault_breaker", self.breaker_service),
            ("bespoke_ab_ledger", self.ledger_service),
        ]
        for name, svc in targets:
            if svc is not None:
                svc.invalidate_cache(new_config_hash)
                invalidated.append(name)
        return tuple(invalidated)

    def transition(self, cmd: TransitionCommand) -> TransitionReceipt:
        cmd.validate()
        current = self.get_experiment(cmd.exp_id)
        if current is None:
            raise RegistryValidationError(f"Experiment not registered: {cmd.exp_id}")

        next_status, next_block = self._resolve_next_state(current, cmd)
        outcome = self.store.transition_experiment_atomic(
            exp_id=cmd.exp_id,
            action=cmd.action.upper(),
            expected_rev=cmd.expected_rev,
            new_status=next_status,
            new_block=next_block,
            new_guardrail_cap=cmd.guardrail_cap,
            actor=cmd.actor,
            reason=cmd.reason,
        )
        new_hash = str(outcome["new_config_hash"])
        invalidated = self._broadcast_invalidation(new_hash)

        return TransitionReceipt(
            exp_id=cmd.exp_id,
            action=cmd.action.upper(),
            previous_status=str(outcome["previous_status"]),
            new_status=str(outcome["new_status"]),
            previous_rev=int(outcome["previous_rev"]),
            new_rev=int(outcome["new_rev"]),
            previous_config_hash=str(outcome["previous_config_hash"]),
            new_config_hash=new_hash,
            active_block=str(outcome["active_block"]),
            guardrail_cap=float(outcome["guardrail_cap"]),
            invalidated_caches=invalidated,
            degraded_storage=self.store.degraded_storage,
            fallback_reason=self.store.fallback_reason,
        )
