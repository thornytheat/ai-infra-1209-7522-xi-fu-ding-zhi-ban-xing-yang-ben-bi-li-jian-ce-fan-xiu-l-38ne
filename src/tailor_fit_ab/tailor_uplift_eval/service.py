"""Safe cohort uplift, Welch Z-score, and calibration evaluation service.

The calibration and counting reduction is expressed as mergeable accumulators so
that evaluating a dataset in chunks (arbitrary order, empty shards included)
produces bit-identical results to evaluating the whole batch at once.  All
per-order state is folded into fixed-size integer counters/histograms, keeping
extra peak memory constant regardless of cohort size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from tailor_fit_ab.tailor_uplift_eval.contracts import (
    CohortOutcome,
    UpliftBatch,
    UpliftReport,
    UpliftValidationError,
)

# Fixed-point scale used for order-independent calibration accumulation.
CALIBRATION_SCALE = 1_000_000
DEFAULT_CALIBRATION_BINS = 10


class CalibrationAccumulator:
    """Mergeable ECE/Brier sketch with fixed memory (O(num_bins)).

    Probabilities are quantized to integer micro-units before accumulation, so
    the partial sums are exact integers.  Merging chunks is therefore both
    associative and commutative and cannot drift with chunk boundaries or
    arrival order.
    """

    __slots__ = (
        "num_bins",
        "bin_counts",
        "bin_prob_micro_sums",
        "bin_label_sums",
        "total",
        "squared_error_micro2",
    )

    def __init__(self, num_bins: int = DEFAULT_CALIBRATION_BINS) -> None:
        if num_bins <= 0:
            raise UpliftValidationError("num_bins must be positive")
        self.num_bins = int(num_bins)
        self.bin_counts = [0] * self.num_bins
        self.bin_prob_micro_sums = [0] * self.num_bins
        self.bin_label_sums = [0] * self.num_bins
        self.total = 0
        self.squared_error_micro2 = 0

    def add_samples(
        self,
        probs: Iterable[float],
        labels: Iterable[int],
    ) -> None:
        # Avoid copying caller-owned sequences: iterate in place where possible.
        try:
            prob_len = len(probs)  # type: ignore[arg-type]
            label_len = len(labels)  # type: ignore[arg-type]
        except TypeError:
            probs = list(probs)
            labels = list(labels)
            prob_len = len(probs)
            label_len = len(labels)
        if prob_len != label_len:
            raise UpliftValidationError("probs and labels lengths must match")
        for prob, lbl in zip(probs, labels):
            p_val = float(prob)
            if not (0.0 <= p_val <= 1.0):
                raise UpliftValidationError(f"probability out of [0, 1]: {prob}")
            label_int = int(lbl)
            if label_int not in (0, 1):
                raise UpliftValidationError(f"actual label must be 0 or 1: {lbl}")
            idx = min(self.num_bins - 1, max(0, int(p_val * self.num_bins)))
            prob_micro = int(round(p_val * CALIBRATION_SCALE))
            self.bin_counts[idx] += 1
            self.bin_prob_micro_sums[idx] += prob_micro
            self.bin_label_sums[idx] += label_int
            diff_micro = prob_micro - label_int * CALIBRATION_SCALE
            self.squared_error_micro2 += diff_micro * diff_micro
            self.total += 1

    def merge(self, other: "CalibrationAccumulator") -> None:
        if self.num_bins != other.num_bins:
            raise UpliftValidationError(
                "Cannot merge calibration accumulators with different num_bins"
            )
        for idx in range(self.num_bins):
            self.bin_counts[idx] += other.bin_counts[idx]
            self.bin_prob_micro_sums[idx] += other.bin_prob_micro_sums[idx]
            self.bin_label_sums[idx] += other.bin_label_sums[idx]
        self.total += other.total
        self.squared_error_micro2 += other.squared_error_micro2

    def merged(self, other: "CalibrationAccumulator") -> "CalibrationAccumulator":
        combined = CalibrationAccumulator(self.num_bins)
        combined.bin_counts = list(self.bin_counts)
        combined.bin_prob_micro_sums = list(self.bin_prob_micro_sums)
        combined.bin_label_sums = list(self.bin_label_sums)
        combined.total = self.total
        combined.squared_error_micro2 = self.squared_error_micro2
        combined.merge(other)
        return combined

    def ece(self) -> float:
        if self.total == 0:
            return 0.0
        ece = 0.0
        for idx in range(self.num_bins):
            count = self.bin_counts[idx]
            if count == 0:
                continue
            avg_conf = self.bin_prob_micro_sums[idx] / (count * CALIBRATION_SCALE)
            avg_acc = self.bin_label_sums[idx] / count
            ece += (count / self.total) * abs(avg_acc - avg_conf)
        return ece

    def brier(self) -> float:
        if self.total == 0:
            return 0.0
        return self.squared_error_micro2 / (self.total * CALIBRATION_SCALE * CALIBRATION_SCALE)


def compute_brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute Brier score over predicted alteration probabilities and binary labels."""
    if not probs:
        return 0.0
    acc = CalibrationAccumulator()
    acc.add_samples(probs, labels)
    return acc.brier()


def compute_ece_score(
    probs: Sequence[float],
    labels: Sequence[int],
    num_bins: int = DEFAULT_CALIBRATION_BINS,
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) over [0, 1]."""
    if not probs:
        return 0.0
    acc = CalibrationAccumulator(num_bins=num_bins)
    acc.add_samples(probs, labels)
    return acc.ece()


@dataclass
class CohortAggregate:
    """Mergeable cohort counters plus a fixed-size calibration sketch."""

    cohort_name: str
    fit_successes: int = 0
    alterations: int = 0
    total_orders: int = 0
    calibration: CalibrationAccumulator = field(
        default_factory=CalibrationAccumulator
    )

    def add_outcome(self, outcome: CohortOutcome) -> None:
        # Empty shards are legitimate no-ops in chunked evaluation.
        outcome.validate()
        self.add_counts(
            fit_successes=outcome.fit_successes,
            alterations=outcome.alterations,
            total_orders=outcome.total_orders,
        )
        if outcome.predicted_probs or outcome.actual_labels:
            self.calibration.add_samples(
                outcome.predicted_probs, outcome.actual_labels
            )

    def add_counts(
        self,
        fit_successes: int,
        alterations: int,
        total_orders: int,
    ) -> None:
        """Fold a single order counter frame without retaining any per-order state."""
        if total_orders < 0 or fit_successes < 0 or alterations < 0:
            raise UpliftValidationError(
                f"Cohort {self.cohort_name} counts cannot be negative"
            )
        if fit_successes > total_orders or alterations > total_orders:
            raise UpliftValidationError(
                f"Cohort {self.cohort_name} successes/alterations exceed total_orders"
            )
        self.fit_successes += fit_successes
        self.alterations += alterations
        self.total_orders += total_orders

    def add_order(self, prob: float, label: int) -> None:
        """Fold one predicted-probability/label pair into the fixed-size sketch."""
        self.calibration.add_samples((prob,), (label,))

    def merge(self, other: "CohortAggregate") -> None:
        self.fit_successes += other.fit_successes
        self.alterations += other.alterations
        self.total_orders += other.total_orders
        self.calibration.merge(other.calibration)

    def to_outcome(self) -> CohortOutcome:
        # Calibration samples cannot be reconstructed from the sketch by design
        # (that is what keeps memory bounded); counters are preserved exactly.
        return CohortOutcome(
            cohort_name=self.cohort_name,
            fit_successes=self.fit_successes,
            alterations=self.alterations,
            total_orders=self.total_orders,
        )


def cohort_from_dict(raw: dict[str, Any]) -> CohortOutcome:
    if not isinstance(raw, dict):
        raise UpliftValidationError("Cohort specification must be a JSON object")
    cohort = CohortOutcome(
        cohort_name=str(raw["cohort_name"]),
        fit_successes=int(raw["fit_successes"]),
        alterations=int(raw["alterations"]),
        total_orders=int(raw["total_orders"]),
        predicted_probs=tuple(float(x) for x in raw.get("predicted_probs", ())),
        actual_labels=tuple(int(x) for x in raw.get("actual_labels", ())),
    )
    cohort.validate()
    return cohort


class TailorUpliftEvaluator:
    """Evaluates treatment fit uplift and alteration guardrails with empty/negative cohort safety."""

    def __init__(
        self,
        max_allowed_alter_delta: float = 0.015,
        max_ece: float = 0.08,
        min_orders_per_cohort: int = 20,
    ) -> None:
        self.max_allowed_alter_delta = max_allowed_alter_delta
        self.max_ece = max_ece
        self.min_orders_per_cohort = min_orders_per_cohort

    @staticmethod
    def _stream(
        cohort_name: str,
        shards: Iterable[CohortOutcome | CohortAggregate],
        into: "CohortAggregate | None" = None,
    ) -> CohortAggregate:
        """Fold shards into one aggregate in a single O(1)-memory pass."""
        agg = into or CohortAggregate(cohort_name=cohort_name)
        for shard in shards:
            if isinstance(shard, CohortAggregate):
                agg.merge(shard)
            else:
                agg.add_outcome(shard)
        return agg

    def evaluate(
        self,
        control: CohortOutcome,
        treatment: CohortOutcome,
    ) -> UpliftReport:
        return self.evaluate_aggregates(
            self._stream(control.cohort_name, (control,)),
            self._stream(treatment.cohort_name, (treatment,)),
        )

    def evaluate_sharded(
        self,
        control_shards: Iterable[CohortOutcome | CohortAggregate],
        treatment_shards: Iterable[CohortOutcome | CohortAggregate],
        control_name: str = "control",
        treatment_name: str = "treatment",
    ) -> UpliftReport:
        """Evaluate unordered, possibly-empty chunks exactly as one whole batch.

        Shards are folded in a single streaming pass (no materialized list and
        no shard_name peek), so chunk boundaries, arrival order, and empty
        shards never change the final verdict.
        """
        return self.evaluate_aggregates(
            self._stream(control_name, control_shards),
            self._stream(treatment_name, treatment_shards),
        )

    def evaluate_batch(self, batch: UpliftBatch) -> UpliftReport:
        batch.validate()
        return self.evaluate_sharded(
            batch.control_shards,
            batch.treatment_shards,
            control_name=batch.control_name,
            treatment_name=batch.treatment_name,
        )

    def evaluate_aggregates(
        self,
        control: CohortAggregate,
        treatment: CohortAggregate,
    ) -> UpliftReport:
        if control.total_orders == 0 or treatment.total_orders == 0:
            return UpliftReport(
                status_code="EMPTY_COHORT",
                control_fit_rate=0.0,
                treatment_fit_rate=0.0,
                control_alter_rate=0.0,
                treatment_alter_rate=0.0,
                relative_fit_uplift=0.0,
                absolute_alter_diff=0.0,
                welch_z=0.0,
                ece_score=0.0,
                brier_score=0.0,
                guardrail_passed=False,
                warnings=("EMPTY_COHORT_ZERO_DENOMINATOR_GUARDED",),
            )

        ctrl_fit_rate = control.fit_successes / control.total_orders
        trt_fit_rate = treatment.fit_successes / treatment.total_orders
        ctrl_alter_rate = control.alterations / control.total_orders
        trt_alter_rate = treatment.alterations / treatment.total_orders

        if (
            control.fit_successes == 0 and treatment.fit_successes == 0
        ) or (
            control.alterations == control.total_orders
            and treatment.alterations == treatment.total_orders
        ):
            combined = control.calibration.merged(treatment.calibration)
            return UpliftReport(
                status_code="ALL_NEGATIVE_BUCKET",
                control_fit_rate=round(ctrl_fit_rate, 6),
                treatment_fit_rate=round(trt_fit_rate, 6),
                control_alter_rate=round(ctrl_alter_rate, 6),
                treatment_alter_rate=round(trt_alter_rate, 6),
                relative_fit_uplift=0.0,
                absolute_alter_diff=round(trt_alter_rate - ctrl_alter_rate, 6),
                welch_z=0.0,
                ece_score=round(combined.ece(), 6),
                brier_score=round(combined.brier(), 6),
                guardrail_passed=False,
                warnings=("ALL_NEGATIVE_BUCKET_DEGRADED",),
            )

        warnings: list[str] = []
        if ctrl_fit_rate <= 0.0:
            rel_uplift = 0.0
            warnings.append("CONTROL_FIT_RATE_ZERO_GUARDED")
        else:
            rel_uplift = (trt_fit_rate - ctrl_fit_rate) / ctrl_fit_rate

        abs_alter_diff = trt_alter_rate - ctrl_alter_rate

        var_ctrl = (ctrl_fit_rate * (1.0 - ctrl_fit_rate)) / control.total_orders
        var_trt = (trt_fit_rate * (1.0 - trt_fit_rate)) / treatment.total_orders
        se_fit = math.sqrt(var_ctrl + var_trt + 1e-12)
        welch_z = (trt_fit_rate - ctrl_fit_rate) / se_fit

        combined = control.calibration.merged(treatment.calibration)
        ece_val = combined.ece()
        brier_val = combined.brier()

        if (
            control.total_orders < self.min_orders_per_cohort
            or treatment.total_orders < self.min_orders_per_cohort
        ):
            warnings.append("LOW_COHORT_SAMPLE_VOLUME")

        guardrail_ok = (
            abs_alter_diff <= self.max_allowed_alter_delta
            and ece_val <= self.max_ece
            and control.total_orders >= self.min_orders_per_cohort
            and treatment.total_orders >= self.min_orders_per_cohort
        )
        status_code = "UPLIFT_PASSED" if guardrail_ok else "UPLIFT_GUARDRAIL_BLOCKED"

        return UpliftReport(
            status_code=status_code,
            control_fit_rate=round(ctrl_fit_rate, 6),
            treatment_fit_rate=round(trt_fit_rate, 6),
            control_alter_rate=round(ctrl_alter_rate, 6),
            treatment_alter_rate=round(trt_alter_rate, 6),
            relative_fit_uplift=round(rel_uplift, 6),
            absolute_alter_diff=round(abs_alter_diff, 6),
            welch_z=round(welch_z, 6),
            ece_score=round(ece_val, 6),
            brier_score=round(brier_val, 6),
            guardrail_passed=guardrail_ok,
            warnings=tuple(warnings),
        )
