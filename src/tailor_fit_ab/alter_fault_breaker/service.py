"""Shifted LogSumExp/Softmax, Helmholtz free-energy OOD guard, and alteration breaker."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Sequence

from tailor_fit_ab.alter_fault_breaker.contracts import (
    BreakerCertificate,
    BreakerEvaluationRequest,
    BreakerGuardrailConfig,
    BreakerValidationError,
)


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
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def evaluate(
        self,
        req: BreakerEvaluationRequest,
        config: BreakerGuardrailConfig | None = None,
    ) -> BreakerCertificate:
        req.validate()
        cfg = config or self.default_config
        cfg.validate()

        if self._active_config_hash and self._active_config_hash != cfg.config_hash:
            self._cache.clear()
        self._active_config_hash = cfg.config_hash

        cache_key = self._build_cache_key(req, cfg)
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
            )

        lse = shifted_logsumexp(req.risk_logits, temperature=cfg.temperature)
        probs = tuple(round(p, 8) for p in shifted_softmax(req.risk_logits, temperature=cfg.temperature))
        free_energy = -cfg.temperature * lse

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
        )
        self._cache[cache_key] = cert
        return cert
