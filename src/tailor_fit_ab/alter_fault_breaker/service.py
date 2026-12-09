"""Shifted LogSumExp/Softmax, Helmholtz free-energy OOD guard, and alteration breaker."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from tailor_fit_ab.alter_fault_breaker.contracts import (
    BreakerBatchVerdict,
    BreakerCertificate,
    BreakerEvaluationRequest,
    BreakerGuardrailConfig,
    BreakerOrderObservation,
    BreakerValidationError,
)

# Fixed-point scale for order-independent alteration-rate aggregation.
ALTERATION_SCALE = 1_000_000
_OOD_ENERGY_SENTINEL = float("-inf")


def _validate_logits(logits: Sequence[float], temperature: float) -> list[float]:
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise BreakerValidationError(f"temperature must be finite and positive, got {temperature}")
    if not logits:
        raise BreakerValidationError("logits must not be empty")
    scaled: list[float] = []
    for item in logits:
        val = float(item)
        if not math.isfinite(val):
            raise BreakerValidationError(f"Non-finite logit encountered: {item!r}")
        scaled.append(val / temperature)
    return scaled


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute overflow/underflow-safe LogSumExp(logits / T) via max-shift."""
    scaled = _validate_logits(logits, temperature)
    max_val = max(scaled)
    acc = 0.0
    for val in scaled:
        acc += math.exp(val - max_val)
    return max_val + math.log(acc)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable Softmax probabilities on extreme logits."""
    scaled = _validate_logits(logits, temperature)
    max_val = max(scaled)
    exps = [math.exp(val - max_val) for val in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return [uniform for _ in scaled]
    return [val / denom for val in exps]


def helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x; T) = -T * LogSumExp(logits / T)."""
    lse = shifted_logsumexp(logits, temperature=temperature)
    return -temperature * lse


class BreakerBatchAccumulator:
    """Streaming, mergeable settlement state for a whole alteration batch.

    Per-order data is folded immediately into a handful of integer/float
    scalars, so memory stays constant (independent of batch size) and any
    chunking/arrival order produces the same aggregate verdict.  Observations
    fenced to a superseded version are ignored instead of raising.
    """

    __slots__ = (
        "config",
        "active_rev",
        "active_config_hash",
        "total_orders",
        "total_alterations_micro",
        "ood_rejected_count",
        "energy_ood_seen",
        "znorm_ood_seen",
        "max_free_energy",
        "max_abs_z_norm",
        "ignored_stale_orders",
    )

    def __init__(
        self,
        config: BreakerGuardrailConfig,
        active_rev: int | None = None,
        active_config_hash: str | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.active_rev = active_rev
        self.active_config_hash = active_config_hash
        self.total_orders = 0
        self.total_alterations_micro = 0
        self.ood_rejected_count = 0
        self.energy_ood_seen = False
        self.znorm_ood_seen = False
        self.max_free_energy = _OOD_ENERGY_SENTINEL
        self.max_abs_z_norm = 0.0
        self.ignored_stale_orders = 0

    def _is_stale(self, obs: BreakerOrderObservation) -> bool:
        if obs.config_hash is not None and self.active_config_hash is not None:
            if obs.config_hash != self.active_config_hash:
                return True
        if obs.observed_rev is not None and self.active_rev is not None:
            if obs.observed_rev < self.active_rev:
                return True
        return False

    def add_observation(self, obs: BreakerOrderObservation) -> None:
        obs.validate()
        if self._is_stale(obs):
            self.ignored_stale_orders += 1
            return

        sample_count = int(obs.sample_count)
        self.total_orders += sample_count
        if sample_count:
            self.total_alterations_micro += int(
                round(obs.alteration_rate * ALTERATION_SCALE)
            ) * sample_count

        ood = False
        if obs.risk_logits:
            free_energy = helmholtz_free_energy(
                obs.risk_logits, temperature=self.config.temperature
            )
            if free_energy > self.max_free_energy:
                self.max_free_energy = free_energy
            if free_energy > self.config.max_helmholtz_energy:
                ood = True
                self.energy_ood_seen = True
        abs_z = abs(float(obs.telemetry_z_norm))
        if abs_z > self.max_abs_z_norm:
            self.max_abs_z_norm = abs_z
        if abs_z > self.config.max_z_norm:
            ood = True
            self.znorm_ood_seen = True
        if ood and sample_count:
            self.ood_rejected_count += sample_count

    def merge(self, other: "BreakerBatchAccumulator") -> None:
        if self.config.config_hash != other.config.config_hash:
            raise BreakerValidationError(
                "Cannot merge breaker accumulators from different config revisions"
            )
        self.total_orders += other.total_orders
        self.total_alterations_micro += other.total_alterations_micro
        self.ood_rejected_count += other.ood_rejected_count
        self.energy_ood_seen = self.energy_ood_seen or other.energy_ood_seen
        self.znorm_ood_seen = self.znorm_ood_seen or other.znorm_ood_seen
        if other.max_free_energy > self.max_free_energy:
            self.max_free_energy = other.max_free_energy
        if other.max_abs_z_norm > self.max_abs_z_norm:
            self.max_abs_z_norm = other.max_abs_z_norm
        self.ignored_stale_orders += other.ignored_stale_orders

    def aggregate_alteration_rate(self) -> float:
        if self.total_orders == 0:
            return 0.0
        return self.total_alterations_micro / (self.total_orders * ALTERATION_SCALE)

    def verdict(self, candidate_block: str) -> BreakerBatchVerdict:
        reasons: list[str] = []
        agg_rate = self.aggregate_alteration_rate()
        if agg_rate > self.config.max_alteration_rate:
            reasons.append("ALTERATION_RATE_BREACH")
        if self.energy_ood_seen:
            reasons.append("HELMHOLTZ_OOD_REJECT")
        if self.znorm_ood_seen:
            reasons.append("TELEMETRY_ZNORM_OOD")
        tripped = len(reasons) > 0
        effective_block = self.config.baseline_block if tripped else candidate_block
        max_fe = (
            self.max_free_energy
            if self.max_free_energy != _OOD_ENERGY_SENTINEL
            else None
        )
        return BreakerBatchVerdict(
            total_orders=self.total_orders,
            total_alterations_micro=self.total_alterations_micro,
            aggregate_alteration_rate=round(agg_rate, 6),
            ood_rejected_count=self.ood_rejected_count,
            max_free_energy=round(max_fe, 8) if max_fe is not None else None,
            max_abs_z_norm=round(self.max_abs_z_norm, 8),
            tripped=tripped,
            trip_reasons=tuple(reasons),
            effective_block=effective_block,
            config_hash=self.config.config_hash,
            version_fenced=self.active_rev is not None,
            ignored_stale_orders=self.ignored_stale_orders,
        )


class AlterFaultBreaker:
    """Evaluates garment alteration breaches and OOD free-energy triggers with config cache."""

    def __init__(self, default_config: BreakerGuardrailConfig | None = None) -> None:
        cfg = default_config or BreakerGuardrailConfig()
        cfg.validate()
        self.default_config = cfg
        self._cache: dict[str, BreakerCertificate] = {}
        self._active_config_hash: str = cfg.config_hash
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

    def _build_cache_key(
        self,
        req: BreakerEvaluationRequest,
        cfg: BreakerGuardrailConfig,
        active_rev: int | None = None,
        active_config_hash: str | None = None,
        current_block: str | None = None,
        force_fence: bool = False,
    ) -> str:
        payload = json.dumps(
            {
                "config_hash": cfg.config_hash,
                "max_alter": cfg.max_alteration_rate,
                "max_energy": cfg.max_helmholtz_energy,
                "max_z": cfg.max_z_norm,
                "temp": cfg.temperature,
                "baseline": cfg.baseline_block,
                "order_id": req.order_id,
                "exp_id": req.exp_id,
                "candidate_block": req.candidate_block,
                "alteration_rate": round(req.alteration_rate, 8),
                "risk_logits": [round(float(x), 8) for x in req.risk_logits],
                "telemetry_z_norm": round(req.telemetry_z_norm, 8),
                "observed_rev": req.observed_rev,
                "observed_config_hash": req.observed_config_hash,
                "active_rev": active_rev,
                "active_config_hash": active_config_hash,
                "current_block": current_block,
                "force_fence": force_fence,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def evaluate(
        self,
        req: BreakerEvaluationRequest,
        config: BreakerGuardrailConfig | None = None,
        active_rev: int | None = None,
        active_config_hash: str | None = None,
        current_block: str | None = None,
        force_fence: bool = False,
    ) -> BreakerCertificate:
        """Evaluate one order, optionally fencing it against the live version.

        When the observation belongs to a superseded revision (older
        ``observed_rev`` or a different ``observed_config_hash``), the
        evaluation is fenced: it cannot trip the breaker nor roll the live
        block back.  This stops a late rework from an already-rolled-back
        version from raising an alert against the version now in service.
        """
        req.validate()
        cfg = config or self.default_config
        cfg.validate()

        if self._active_config_hash and self._active_config_hash != cfg.config_hash:
            self._cache.clear()
        self._active_config_hash = cfg.config_hash

        fence_hash = active_config_hash if active_config_hash is not None else cfg.config_hash
        stale = force_fence
        if req.observed_config_hash is not None and req.observed_config_hash != fence_hash:
            stale = True
        if (
            req.observed_rev is not None
            and active_rev is not None
            and req.observed_rev < active_rev
        ):
            stale = True

        cache_key = self._build_cache_key(
            req, cfg, active_rev, fence_hash, current_block, force_fence
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return BreakerCertificate(
                order_id=cached.order_id,
                exp_id=cached.exp_id,
                tripped=cached.tripped,
                trip_reasons=cached.trip_reasons,
                effective_block=cached.effective_block,
                fallback_block=cached.fallback_block,
                probabilities=cached.probabilities,
                log_sum_exp=cached.log_sum_exp,
                helmholtz_free_energy=cached.helmholtz_free_energy,
                ood_rejected=cached.ood_rejected,
                config_hash=cached.config_hash,
                cache_hit=True,
                stale_fenced=cached.stale_fenced,
                observed_rev=cached.observed_rev,
                active_rev=cached.active_rev,
            )

        lse = shifted_logsumexp(req.risk_logits, temperature=cfg.temperature)
        probs = tuple(round(p, 8) for p in shifted_softmax(req.risk_logits, temperature=cfg.temperature))
        free_energy = -cfg.temperature * lse

        if stale:
            # Fenced: leave the live block untouched regardless of the scores.
            cert = BreakerCertificate(
                order_id=req.order_id,
                exp_id=req.exp_id,
                tripped=False,
                trip_reasons=(),
                effective_block=current_block or req.candidate_block,
                fallback_block=cfg.baseline_block,
                probabilities=probs,
                log_sum_exp=round(lse, 8),
                helmholtz_free_energy=round(free_energy, 8),
                ood_rejected=False,
                config_hash=cfg.config_hash,
                cache_hit=False,
                stale_fenced=True,
                observed_rev=req.observed_rev,
                active_rev=active_rev,
            )
            self._cache[cache_key] = cert
            return cert

        reasons: list[str] = []
        if req.alteration_rate > cfg.max_alteration_rate:
            reasons.append("ALTERATION_RATE_BREACH")

        ood_rejected = False
        if free_energy > cfg.max_helmholtz_energy:
            reasons.append("HELMHOLTZ_OOD_REJECT")
            ood_rejected = True
        if abs(req.telemetry_z_norm) > cfg.max_z_norm:
            reasons.append("TELEMETRY_ZNORM_OOD")
            ood_rejected = True

        tripped = len(reasons) > 0
        effective_block = cfg.baseline_block if tripped else req.candidate_block

        cert = BreakerCertificate(
            order_id=req.order_id,
            exp_id=req.exp_id,
            tripped=tripped,
            trip_reasons=tuple(reasons),
            effective_block=effective_block,
            fallback_block=cfg.baseline_block,
            probabilities=probs,
            log_sum_exp=round(lse, 8),
            helmholtz_free_energy=round(free_energy, 8),
            ood_rejected=ood_rejected,
            config_hash=cfg.config_hash,
            cache_hit=False,
            stale_fenced=False,
            observed_rev=req.observed_rev,
            active_rev=active_rev,
        )
        self._cache[cache_key] = cert
        return cert

    def new_batch_accumulator(
        self,
        config: BreakerGuardrailConfig | None = None,
        active_rev: int | None = None,
    ) -> BreakerBatchAccumulator:
        cfg = config or self.default_config
        return BreakerBatchAccumulator(
            config=cfg,
            active_rev=active_rev,
            active_config_hash=cfg.config_hash,
        )

    def evaluate_batch(
        self,
        observations: Iterable[BreakerOrderObservation],
        candidate_block: str,
        config: BreakerGuardrailConfig | None = None,
        active_rev: int | None = None,
    ) -> BreakerBatchVerdict:
        """Settle a whole alteration batch regardless of shard order or empty shards.

        Observations are consumed as a stream, so a lazy generator of any size
        never materialises the whole batch in memory.
        """
        acc = self.new_batch_accumulator(config=config, active_rev=active_rev)
        for obs in observations:
            acc.add_observation(obs)
        return acc.verdict(candidate_block)
