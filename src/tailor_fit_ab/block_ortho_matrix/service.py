"""Order-invariant priority conflict arbitration and config_hash cache for pattern layers."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from tailor_fit_ab.block_ortho_matrix.contracts import (
    ArbitrationConflict,
    LayerCandidate,
    MatrixArbitrationError,
    MatrixDecision,
)


def candidate_total_order_key(cand: LayerCandidate) -> tuple[int, float, str]:
    """Total-order ranking key: higher priority_rank, higher layer_weight, smaller exp_id."""
    return (-cand.priority_rank, -round(cand.layer_weight, 9), cand.exp_id)


def build_candidates_from_dicts(raw_items: Sequence[dict[str, Any]], config_hash: str = "seed") -> list[LayerCandidate]:
    """Convert raw configuration dictionaries into validated LayerCandidate objects."""
    if not isinstance(raw_items, (list, tuple)):
        raise MatrixArbitrationError("Candidates payload must be a list")
    result: list[LayerCandidate] = []
    for item in raw_items:
        cand = LayerCandidate(
            exp_id=str(item["exp_id"]),
            layer_id=str(item["layer_id"]),
            exclusivity_domain=str(item["exclusivity_domain"]),
            pattern_block=str(item["pattern_block"]),
            priority_rank=int(item["priority_rank"]),
            layer_weight=float(item["layer_weight"]),
            is_orthogonal=bool(item.get("is_orthogonal", True)),
            config_hash=str(item.get("config_hash", config_hash)),
            variant=str(item.get("variant", "default")),
        )
        cand.validate()
        result.append(cand)
    return result


class BlockOrthoMatrix:
    """Arbitrates orthogonal layers vs mutually exclusive pattern domains with config_hash cache."""

    def __init__(self) -> None:
        self._cache: dict[str, MatrixDecision] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        cleared = len(self._cache)
        self._cache.clear()
        if new_config_hash is not None:
            self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def _canonical_cache_key(self, candidates: Sequence[LayerCandidate], config_hash: str) -> str:
        canonical_items = sorted(
            (
                cand.exp_id,
                cand.layer_id,
                cand.exclusivity_domain,
                cand.pattern_block,
                cand.priority_rank,
                round(cand.layer_weight, 9),
                cand.is_orthogonal,
                cand.variant,
            )
            for cand in candidates
        )
        payload = json.dumps({"config_hash": config_hash, "candidates": canonical_items}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def arbitrate(
        self,
        candidates: Sequence[LayerCandidate],
        config_hash: str = "seed",
    ) -> MatrixDecision:
        """Select non-conflicting pattern-block experiments regardless of candidate list order."""
        for cand in candidates:
            cand.validate()

        if self._active_config_hash and self._active_config_hash != config_hash:
            self._cache.clear()
        self._active_config_hash = config_hash

        cache_key = self._canonical_cache_key(candidates, config_hash)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return MatrixDecision(
                selected_candidates=cached.selected_candidates,
                conflicts=cached.conflicts,
                order_invariant_digest=cached.order_invariant_digest,
                config_hash=cached.config_hash,
                cache_hit=True,
                orthogonal_layer_count=cached.orthogonal_layer_count,
                mutex_domain_count=cached.mutex_domain_count,
                warnings=cached.warnings,
            )

        deduped: dict[str, LayerCandidate] = {}
        warnings: list[str] = []
        for cand in sorted(candidates, key=candidate_total_order_key):
            if cand.exp_id in deduped:
                warnings.append(f"DUPLICATE_EXP_ID:{cand.exp_id}")
                continue
            deduped[cand.exp_id] = cand

        mutex_groups: dict[str, list[LayerCandidate]] = {}
        ortho_groups: dict[str, list[LayerCandidate]] = {}
        for cand in deduped.values():
            if cand.is_orthogonal:
                ortho_groups.setdefault(cand.layer_id, []).append(cand)
            else:
                mutex_groups.setdefault(cand.exclusivity_domain, []).append(cand)

        selected: list[LayerCandidate] = []
        conflicts: list[ArbitrationConflict] = []

        for domain in sorted(mutex_groups):
            ranked = sorted(mutex_groups[domain], key=candidate_total_order_key)
            winner = ranked[0]
            selected.append(winner)
            if len(ranked) > 1:
                suppressed = tuple(item.exp_id for item in ranked[1:])
                conflicts.append(
                    ArbitrationConflict(
                        scope_kind="exclusivity_domain",
                        scope_key=domain,
                        winner_exp_id=winner.exp_id,
                        winner_block=winner.pattern_block,
                        suppressed_exp_ids=suppressed,
                        arbitration_rule="RANK_DESC_WEIGHT_DESC_EXPID_ASC",
                    )
                )

        for layer_id in sorted(ortho_groups):
            ranked = sorted(ortho_groups[layer_id], key=candidate_total_order_key)
            winner = ranked[0]
            selected.append(winner)
            if len(ranked) > 1:
                suppressed = tuple(item.exp_id for item in ranked[1:])
                conflicts.append(
                    ArbitrationConflict(
                        scope_kind="orthogonal_layer",
                        scope_key=layer_id,
                        winner_exp_id=winner.exp_id,
                        winner_block=winner.pattern_block,
                        suppressed_exp_ids=suppressed,
                        arbitration_rule="SINGLE_ACTIVE_SLOT_PER_LAYER",
                    )
                )

        selected_sorted = tuple(sorted(selected, key=lambda c: (c.is_orthogonal, c.layer_id, c.exp_id)))
        conflicts_sorted = tuple(sorted(conflicts, key=lambda c: (c.scope_kind, c.scope_key, c.winner_exp_id)))

        digest_payload = json.dumps(
            {
                "config_hash": config_hash,
                "selected": [(c.exp_id, c.pattern_block, c.layer_id) for c in selected_sorted],
                "conflicts": [(c.scope_key, c.winner_exp_id, list(c.suppressed_exp_ids)) for c in conflicts_sorted],
            },
            sort_keys=True,
        )
        invariant_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()

        decision = MatrixDecision(
            selected_candidates=selected_sorted,
            conflicts=conflicts_sorted,
            order_invariant_digest=invariant_digest,
            config_hash=config_hash,
            cache_hit=False,
            orthogonal_layer_count=len(ortho_groups),
            mutex_domain_count=len(mutex_groups),
            warnings=tuple(warnings),
        )
        self._cache[cache_key] = decision
        return decision
