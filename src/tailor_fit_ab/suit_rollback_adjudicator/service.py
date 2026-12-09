"""Per-atelier rollback adjudication: decisive for small stores, spike-safe with pooled data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from tailor_fit_ab.suit_rollback_adjudicator.contracts import (
    AtelierCohortEvidence,
    AtelierRollbackDecision,
    RollbackAdjudicationError,
    RollbackAdjudicationReport,
)

ROLLBACK = "ROLLBACK"
CONTINUE_LOCAL = "CONTINUE_LOCAL_CAUTIOUS"
CONTINUE_POOLED = "CONTINUE_POOLED_CORROBORATED"
FENCED_STALE = "FENCED_STALE"


@dataclass(frozen=True)
class AdjudicationPolicy:
    max_alteration_rate: float = 0.085
    min_orders_per_cohort: int = 20
    baseline_block: str = "baseline_bespoke_block"

    def validate(self) -> None:
        if not (0.0 <= self.max_alteration_rate <= 1.0):
            raise RollbackAdjudicationError(
                "max_alteration_rate must lie in [0, 1]"
            )
        if self.min_orders_per_cohort < 1:
            raise RollbackAdjudicationError("min_orders_per_cohort must be positive")
        if not self.baseline_block.strip():
            raise RollbackAdjudicationError("baseline_block must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_alteration_rate": self.max_alteration_rate,
            "min_orders_per_cohort": self.min_orders_per_cohort,
            "baseline_block": self.baseline_block,
        }


class AtelierRollbackAdjudicator:
    """Decides which atelier + block pairs must roll back to the baseline pattern.

    Decision order (first match wins), which encodes the store-level guardrails:

    1. **Version fence** - evidence from a superseded revision is neutralised so
       it can neither roll back nor stop the block currently in service.
    2. **Local spike wins** - a local alteration rate above the cap forces a
       rollback even when borrowed/pooled samples look healthy; pooled samples
       can never mask a local rework spike.
    3. **Small store decides now** - if the local cohort is below the minimum
       sample, the system does not wait for a full control cohort (that would
       miss tailoring work).  It continues cautiously, using pooled samples only
       as corroboration, never as a pass waiver.
    4. **Sufficient sample** - rollback on a breach, otherwise continue.
    """

    def __init__(self, policy: AdjudicationPolicy | None = None) -> None:
        self.policy = policy or AdjudicationPolicy()
        self.policy.validate()

    def _pooled_rate(self, evidence: AtelierCohortEvidence) -> float:
        orders = evidence.treatment_orders + evidence.borrowed_orders
        if orders == 0:
            return 0.0
        alterations = evidence.treatment_alterations + evidence.borrowed_alterations
        return alterations / orders

    def adjudicate(
        self,
        evidence: AtelierCohortEvidence,
        active_rev: int | None = None,
        active_config_hash: str | None = None,
    ) -> AtelierRollbackDecision:
        evidence.validate()
        local_orders = evidence.treatment_orders
        local_rate = (
            evidence.treatment_alterations / local_orders if local_orders else 0.0
        )
        pooled_rate = self._pooled_rate(evidence)
        sufficient = (
            evidence.control_orders >= self.policy.min_orders_per_cohort
            and evidence.treatment_orders >= self.policy.min_orders_per_cohort
        )
        reasons: list[str] = []

        stale = False
        if (
            evidence.observed_rev is not None
            and active_rev is not None
            and evidence.observed_rev < active_rev
        ):
            stale = True
        if (
            evidence.config_hash is not None
            and active_config_hash is not None
            and evidence.config_hash != active_config_hash
        ):
            stale = True

        if stale:
            return AtelierRollbackDecision(
                atelier_id=evidence.atelier_id,
                exp_id=evidence.exp_id,
                block_id=evidence.block_id,
                decision=FENCED_STALE,
                reasons=("STALE_VERSION_EVIDENCE_FENCED",),
                local_alteration_rate=round(local_rate, 6),
                pooled_alteration_rate=round(pooled_rate, 6),
                control_orders=evidence.control_orders,
                treatment_orders=evidence.treatment_orders,
                sample_sufficient=sufficient,
                borrowed_samples_used=False,
                effective_block=evidence.block_id,
                stale_fenced=True,
                observed_rev=evidence.observed_rev,
                active_rev=active_rev,
            )

        if local_rate > self.policy.max_alteration_rate:
            reasons.append("LOCAL_ALTERATION_SPIKE")
            if evidence.borrowed_orders:
                reasons.append("POOLED_SAMPLES_CANNOT_MASK_LOCAL_SPIKE")
            return AtelierRollbackDecision(
                atelier_id=evidence.atelier_id,
                exp_id=evidence.exp_id,
                block_id=evidence.block_id,
                decision=ROLLBACK,
                reasons=tuple(reasons),
                local_alteration_rate=round(local_rate, 6),
                pooled_alteration_rate=round(pooled_rate, 6),
                control_orders=evidence.control_orders,
                treatment_orders=evidence.treatment_orders,
                sample_sufficient=sufficient,
                borrowed_samples_used=bool(evidence.borrowed_orders),
                effective_block=self.policy.baseline_block,
                observed_rev=evidence.observed_rev,
                active_rev=active_rev,
            )

        if not sufficient:
            reasons.append("SMALL_STORE_DECIDES_NOW")
            borrowed_used = evidence.borrowed_orders > 0
            if borrowed_used:
                if pooled_rate > self.policy.max_alteration_rate:
                    reasons.append("BORROWED_COHORT_SPIKE_NOT_ATTRIBUTABLE_TO_LOCAL")
                    borrowed_used = False
                else:
                    reasons.append("POOLED_SAMPLES_CORROBORATE_CONTINUE")
                    decision = CONTINUE_POOLED
                    return AtelierRollbackDecision(
                        atelier_id=evidence.atelier_id,
                        exp_id=evidence.exp_id,
                        block_id=evidence.block_id,
                        decision=decision,
                        reasons=tuple(reasons),
                        local_alteration_rate=round(local_rate, 6),
                        pooled_alteration_rate=round(pooled_rate, 6),
                        control_orders=evidence.control_orders,
                        treatment_orders=evidence.treatment_orders,
                        sample_sufficient=sufficient,
                        borrowed_samples_used=True,
                        effective_block=evidence.block_id,
                        observed_rev=evidence.observed_rev,
                        active_rev=active_rev,
                    )
            reasons.append("LOW_LOCAL_SAMPLE_CONTINUE_TRACKED")
            return AtelierRollbackDecision(
                atelier_id=evidence.atelier_id,
                exp_id=evidence.exp_id,
                block_id=evidence.block_id,
                decision=CONTINUE_LOCAL,
                reasons=tuple(reasons),
                local_alteration_rate=round(local_rate, 6),
                pooled_alteration_rate=round(pooled_rate, 6),
                control_orders=evidence.control_orders,
                treatment_orders=evidence.treatment_orders,
                sample_sufficient=sufficient,
                borrowed_samples_used=borrowed_used,
                effective_block=evidence.block_id,
                observed_rev=evidence.observed_rev,
                active_rev=active_rev,
            )

        reasons.append("LOCAL_ALTERATION_WITHIN_CAP")
        return AtelierRollbackDecision(
            atelier_id=evidence.atelier_id,
            exp_id=evidence.exp_id,
            block_id=evidence.block_id,
            decision=CONTINUE_LOCAL,
            reasons=tuple(reasons),
            local_alteration_rate=round(local_rate, 6),
            pooled_alteration_rate=round(pooled_rate, 6),
            control_orders=evidence.control_orders,
            treatment_orders=evidence.treatment_orders,
            sample_sufficient=sufficient,
            borrowed_samples_used=False,
            effective_block=evidence.block_id,
            observed_rev=evidence.observed_rev,
            active_rev=active_rev,
        )

    def adjudicate_many(
        self,
        evidences: Iterable[AtelierCohortEvidence],
        active_revs: dict[str, int] | None = None,
        active_config_hash: str | None = None,
    ) -> RollbackAdjudicationReport:
        revs = active_revs or {}
        decisions: list[AtelierRollbackDecision] = []
        for evidence in evidences:
            decisions.append(
                self.adjudicate(
                    evidence,
                    active_rev=revs.get(evidence.exp_id),
                    active_config_hash=active_config_hash,
                )
            )
        decisions.sort(key=lambda d: (d.atelier_id, d.exp_id, d.block_id))
        rollback = tuple(d.atelier_id for d in decisions if d.should_rollback)
        cont = tuple(
            d.atelier_id
            for d in decisions
            if d.decision in (CONTINUE_LOCAL, CONTINUE_POOLED)
        )
        fenced = tuple(d.atelier_id for d in decisions if d.stale_fenced)
        warnings: list[str] = []
        if any(d.borrowed_samples_used for d in decisions):
            warnings.append("BORROWED_SAMPLES_USED_AS_CORROBORATION_ONLY")
        if any("SMALL_STORE_DECIDES_NOW" in d.reasons for d in decisions):
            warnings.append("SMALL_STORE_CONTINUED_WITHOUT_FULL_CONTROL_COHORT")
        return RollbackAdjudicationReport(
            decisions=tuple(decisions),
            rollback_ateliers=rollback,
            continue_ateliers=cont,
            stale_fenced_ateliers=fenced,
            policy=self.policy.to_dict(),
            warnings=tuple(warnings),
        )
