"""Offline sensitivity, SRM calibration, permutation invariance, and OOD probe service."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Sequence

from tailor_fit_ab.alter_fault_breaker.contracts import (
    BreakerEvaluationRequest,
    BreakerGuardrailConfig,
)
from tailor_fit_ab.alter_fault_breaker.service import AlterFaultBreaker, shifted_logsumexp
from tailor_fit_ab.bespoke_req_router.service import sha256_bucket
from tailor_fit_ab.block_ortho_matrix.contracts import LayerCandidate
from tailor_fit_ab.block_ortho_matrix.service import BlockOrthoMatrix
from tailor_fit_ab.fit_srm_watchdog.contracts import SrmBucketObservation
from tailor_fit_ab.fit_srm_watchdog.service import FitSrmWatchdog
from tailor_fit_ab.tailor_ab_probe.contracts import (
    ProbeAuditReport,
    ProbeSuiteConfig,
    TemperatureProbePoint,
)


def decimal_logsumexp_oracle(logits: Sequence[float], temperature: float = 1.0) -> float:
    """High-precision 50-digit Decimal oracle for LogSumExp(logits / temperature)."""
    with localcontext() as ctx:
        ctx.prec = 50
        t_dec = Decimal(str(temperature))
        scaled = [Decimal(str(val)) / t_dec for val in logits]
        m_dec = max(scaled)
        sum_exp = sum((val - m_dec).exp() for val in scaled)
        res = m_dec + sum_exp.ln()
        return float(res)


class TailorAbProbe:
    """Runs offline calibration, permutation invariance, precision, and OOD checks."""

    def __init__(self) -> None:
        self.srm_watchdog = FitSrmWatchdog(default_alpha=0.001)
        self.matrix = BlockOrthoMatrix()
        self.breaker = AlterFaultBreaker()

    def _probe_bucket_uniformity(self, cfg: ProbeSuiteConfig) -> tuple[float, float, bool]:
        control_cnt = 0
        treat_cnt = 0
        for idx in range(cfg.num_requests):
            slot = sha256_bucket(f"{cfg.seed_prefix}-{idx:05d}", cfg.layer_salt, modulo=10000)
            if slot < 5000:
                control_cnt += 1
            else:
                treat_cnt += 1
        verdict = self.srm_watchdog.evaluate_srm(
            [
                SrmBucketObservation("control", control_cnt, 0.5),
                SrmBucketObservation("treatment", treat_cnt, 0.5),
            ]
        )
        return verdict.chi_square, verdict.p_value, not verdict.is_srm_alert

    def _probe_permutation_invariance(self, candidates: Sequence[LayerCandidate], config_hash: str) -> bool:
        if len(candidates) < 2:
            return True
        baseline = self.matrix.arbitrate(candidates, config_hash=config_hash)
        reversed_dec = self.matrix.arbitrate(list(reversed(candidates)), config_hash=config_hash)
        rotated = list(candidates[1:]) + [candidates[0]]
        rotated_dec = self.matrix.arbitrate(rotated, config_hash=config_hash)
        return (
            baseline.order_invariant_digest == reversed_dec.order_invariant_digest
            and baseline.order_invariant_digest == rotated_dec.order_invariant_digest
        )

    def _probe_extreme_logits_error(self) -> float:
        cases = (
            (500.0, 498.5, -500.0),
            (-500.0, -499.0, -505.0),
            (500.0, -500.0, 0.0),
        )
        max_err = 0.0
        for logits in cases:
            approx = shifted_logsumexp(logits, temperature=1.0)
            oracle = decimal_logsumexp_oracle(logits, temperature=1.0)
            err = abs(approx - oracle)
            if err > max_err:
                max_err = err
        return max_err

    def _probe_temperature_sweep(self, cfg: ProbeSuiteConfig) -> tuple[list[TemperatureProbePoint], float]:
        sweep: list[TemperatureProbePoint] = []
        total_rejected = 0
        total_checks = 0
        for temp in cfg.temperature_grid:
            guard = BreakerGuardrailConfig(
                max_alteration_rate=0.085,
                max_helmholtz_energy=cfg.max_helmholtz_energy,
                max_z_norm=3.5,
                temperature=temp,
                config_hash=cfg.config_hash,
            )
            rej = 0
            energies: list[float] = []
            for idx, sample_logits in enumerate(cfg.ood_logits_samples):
                cert = self.breaker.evaluate(
                    BreakerEvaluationRequest(
                        order_id=f"PROBE-OOD-{temp}-{idx}",
                        exp_id="EXP_PROBE_OOD",
                        candidate_block="BLK_SOFT_NEAPOLITAN",
                        alteration_rate=0.04,
                        risk_logits=sample_logits,
                        telemetry_z_norm=0.2,
                    ),
                    config=guard,
                )
                energies.append(cert.helmholtz_free_energy)
                if cert.ood_rejected:
                    rej += 1
            total_rejected += rej
            total_checks += len(cfg.ood_logits_samples)
            mean_fe = sum(energies) / len(energies)
            sweep.append(
                TemperatureProbePoint(
                    temperature=temp,
                    ood_rejected_count=rej,
                    total_ood_samples=len(cfg.ood_logits_samples),
                    rejection_rate=round(rej / len(cfg.ood_logits_samples), 6),
                    mean_free_energy=round(mean_fe, 6),
                )
            )
        overall_rate = total_rejected / max(1, total_checks)
        return sweep, round(overall_rate, 6)

    def run_audit(
        self,
        cfg: ProbeSuiteConfig | None = None,
        candidates: Sequence[LayerCandidate] | None = None,
    ) -> ProbeAuditReport:
        conf = cfg or ProbeSuiteConfig()
        conf.validate()

        chi_sq, p_val, uniform_ok = self._probe_bucket_uniformity(conf)
        sample_cands = candidates or [
            LayerCandidate("EXP_B", "layer_shoulder_pad", "dom_upper", "BLK_B", 70, 0.9, False, conf.config_hash),
            LayerCandidate("EXP_A", "layer_shoulder_pad", "dom_upper", "BLK_A", 90, 0.6, False, conf.config_hash),
            LayerCandidate("EXP_C", "layer_drop_taper", "dom_drop", "BLK_C", 80, 0.7, True, conf.config_hash),
        ]
        perm_ok = self._probe_permutation_invariance(sample_cands, conf.config_hash)
        max_err = self._probe_extreme_logits_error()
        sweep, ood_rate = self._probe_temperature_sweep(conf)

        notes: list[str] = []
        if not uniform_ok:
            notes.append("BUCKET_SRM_CALIBRATION_FAILED")
        if not perm_ok:
            notes.append("PERMUTATION_INVARIANCE_FAILED")
        if max_err >= 1e-6:
            notes.append("EXTREME_LOGSUMEXP_PRECISION_EXCEEDED")

        passed = uniform_ok and perm_ok and (max_err < 1e-6) and (ood_rate > 0.0)
        return ProbeAuditReport(
            bucket_chi_square=chi_sq,
            bucket_p_value=p_val,
            bucket_uniform_ok=uniform_ok,
            permutation_invariant=perm_ok,
            ood_rejection_rate=ood_rate,
            extreme_logit_max_err=max_err,
            temperature_sweep=tuple(sweep),
            passed=passed,
            notes=tuple(notes),
        )
