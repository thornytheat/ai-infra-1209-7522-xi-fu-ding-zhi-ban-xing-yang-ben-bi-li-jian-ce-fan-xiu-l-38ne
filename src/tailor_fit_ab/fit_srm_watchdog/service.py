"""SRM chi-square monitor and Welford online mean/variance service."""

from __future__ import annotations

import math
from typing import Any, Sequence

from tailor_fit_ab.fit_srm_watchdog.contracts import (
    SrmBucketObservation,
    SrmValidationError,
    SrmVerdict,
    TelemetrySummary,
    WelfordRunningState,
)


def _gamma_lower_regularized(a: float, x: float) -> float:
    """Series expansion for regularized lower incomplete gamma P(a, x)."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(1, 200):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) <= abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gamma_upper_cf(a: float, x: float) -> float:
    """Lentz continued fraction for regularized upper incomplete gamma Q(a, x)."""
    gln = math.lgamma(a)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for idx in range(1, 200):
        an = -idx * (idx - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi_square_survival_pvalue(chi_sq: float, dof: int) -> float:
    """Compute P(X >= chi_sq) for chi-square distribution with given dof using stdlib math."""
    if dof <= 0:
        raise SrmValidationError(f"Degrees of freedom must be positive, got {dof}")
    if chi_sq <= 0.0:
        return 1.0
    if dof == 1:
        return min(1.0, max(0.0, math.erfc(math.sqrt(chi_sq / 2.0))))
    a = 0.5 * dof
    x = 0.5 * chi_sq
    if x < a + 1.0:
        q_val = 1.0 - _gamma_lower_regularized(a, x)
    else:
        q_val = _gamma_upper_cf(a, x)
    return min(1.0, max(0.0, q_val))


def welford_reduce(values: Sequence[float], sample_ddof: int = 0) -> WelfordRunningState:
    """Run single-pass Welford accumulation resistant to catastrophic cancellation."""
    state = WelfordRunningState()
    for raw in values:
        val = float(raw)
        if not math.isfinite(val):
            raise SrmValidationError(f"Non-finite telemetry value encountered: {raw!r}")
        state.update(val)
    return state


def build_observations_from_dicts(raw_list: Sequence[dict[str, Any]]) -> list[SrmBucketObservation]:
    if not isinstance(raw_list, (list, tuple)):
        raise SrmValidationError("SRM observations must be a list")
    items: list[SrmBucketObservation] = []
    for entry in raw_list:
        obs = SrmBucketObservation(
            variant=str(entry["variant"]),
            observed_count=int(entry["observed_count"]),
            expected_ratio=float(entry["expected_ratio"]),
        )
        obs.validate()
        items.append(obs)
    return items


class FitSrmWatchdog:
    """Monitors traffic split integrity and online alteration-rate stability."""

    def __init__(self, default_alpha: float = 0.001, default_eps: float = 1e-12) -> None:
        if not (0.0 < default_alpha < 1.0):
            raise SrmValidationError("default_alpha must lie in (0, 1)")
        if default_eps <= 0.0:
            raise SrmValidationError("default_eps must be positive")
        self.default_alpha = default_alpha
        self.default_eps = default_eps

    def evaluate_srm(
        self,
        observations: Sequence[SrmBucketObservation],
        alpha: float | None = None,
    ) -> SrmVerdict:
        if len(observations) < 2:
            raise SrmValidationError("SRM requires at least 2 variant buckets")
        for obs in observations:
            obs.validate()

        threshold_alpha = self.default_alpha if alpha is None else float(alpha)
        total = sum(obs.observed_count for obs in observations)
        if total == 0:
            return SrmVerdict(
                chi_square=0.0,
                dof=len(observations) - 1,
                p_value=1.0,
                alpha=threshold_alpha,
                is_srm_alert=False,
                total_traffic=0,
                bucket_deviations={obs.variant: 0.0 for obs in observations},
                status_code="EMPTY_TRAFFIC",
            )

        ratio_sum = sum(obs.expected_ratio for obs in observations)
        chi_sq = 0.0
        deviations: dict[str, float] = {}
        for obs in observations:
            share = obs.expected_ratio / ratio_sum
            expected = total * share
            diff = obs.observed_count - expected
            chi_sq += (diff * diff) / expected
            deviations[obs.variant] = round((obs.observed_count / total) - share, 6)

        dof = len(observations) - 1
        p_val = chi_square_survival_pvalue(chi_sq, dof)
        alert = p_val < threshold_alpha
        return SrmVerdict(
            chi_square=round(chi_sq, 6),
            dof=dof,
            p_value=round(p_val, 8),
            alpha=threshold_alpha,
            is_srm_alert=alert,
            total_traffic=total,
            bucket_deviations=deviations,
            status_code="SRM_MISMATCH_ALERT" if alert else "SRM_BALANCED",
        )

    def summarize_telemetry(
        self,
        cohort_id: str,
        values: Sequence[float],
        baseline_target: float | None = None,
        eps: float | None = None,
    ) -> TelemetrySummary:
        if not cohort_id.strip():
            raise SrmValidationError("cohort_id must be non-empty")
        safe_eps = self.default_eps if eps is None else float(eps)
        if safe_eps <= 0.0:
            raise SrmValidationError("eps must be positive")
        if not values:
            return TelemetrySummary(
                cohort_id=cohort_id,
                count=0,
                mean=0.0,
                variance=0.0,
                std_dev=0.0,
                z_norm=0.0,
                zero_variance_guarded=True,
                min_val=0.0,
                max_val=0.0,
                status_code="EMPTY_SERIES",
                warnings=("EMPTY_TELEMETRY_SERIES",),
            )

        state = welford_reduce(values)
        var_pop = state.variance(sample_ddof=0)
        std_safe = math.sqrt(var_pop + safe_eps)
        zero_var = var_pop <= 1e-18
        warnings: list[str] = []
        if zero_var:
            warnings.append("ZERO_VARIANCE_EPS_GUARDED")

        if baseline_target is None:
            z_norm = 0.0 if zero_var else (state.max_val - state.mean) / std_safe
        else:
            z_norm = (state.mean - float(baseline_target)) / std_safe

        return TelemetrySummary(
            cohort_id=cohort_id,
            count=state.count,
            mean=state.mean,
            variance=var_pop,
            std_dev=math.sqrt(var_pop),
            z_norm=round(z_norm, 6),
            zero_variance_guarded=zero_var,
            min_val=state.min_val,
            max_val=state.max_val,
            status_code="TELEMETRY_ZERO_VAR_GUARDED" if zero_var else "TELEMETRY_OK",
            warnings=tuple(warnings),
        )
