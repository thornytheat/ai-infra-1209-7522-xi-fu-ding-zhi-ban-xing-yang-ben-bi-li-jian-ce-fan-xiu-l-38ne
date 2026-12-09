"""Safe cohort uplift, Welch Z-score, and calibration evaluation service."""

from __future__ import annotations

import math
from typing import Any, Sequence

from tailor_fit_ab.tailor_uplift_eval.contracts import (
    CohortOutcome,
    UpliftReport,
    UpliftValidationError,
)


def compute_brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute Brier score over predicted alteration probabilities and binary labels."""
    if not probs:
        return 0.0
    if len(probs) != len(labels):
        raise UpliftValidationError("probs and labels lengths must match")
    sq_sum = 0.0
    for prob, lbl in zip(probs, labels):
        diff = float(prob) - float(lbl)
        sq_sum += diff * diff
    return sq_sum / len(probs)


def compute_ece_score(
    probs: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) over [0, 1]."""
    if not probs:
        return 0.0
    if len(probs) != len(labels):
        raise UpliftValidationError("probs and labels lengths must match")
    if num_bins <= 0:
        raise UpliftValidationError("num_bins must be positive")

    bin_counts = [0] * num_bins
    bin_prob_sums = [0.0] * num_bins
    bin_label_sums = [0.0] * num_bins

    for prob, lbl in zip(probs, labels):
        p_val = float(prob)
        idx = min(num_bins - 1, max(0, int(p_val * num_bins)))
        bin_counts[idx] += 1
        bin_prob_sums[idx] += p_val
        bin_label_sums[idx] += float(lbl)

    total = len(probs)
    ece = 0.0
    for idx in range(num_bins):
        count = bin_counts[idx]
        if count == 0:
            continue
        avg_conf = bin_prob_sums[idx] / count
        avg_acc = bin_label_sums[idx] / count
        ece += (count / total) * abs(avg_acc - avg_conf)
    return ece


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

    def evaluate(
        self,
        control: CohortOutcome,
        treatment: CohortOutcome,
    ) -> UpliftReport:
        control.validate()
        treatment.validate()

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
            combined_probs = [*control.predicted_probs, *treatment.predicted_probs]
            combined_labels = [*control.actual_labels, *treatment.actual_labels]
            return UpliftReport(
                status_code="ALL_NEGATIVE_BUCKET",
                control_fit_rate=round(ctrl_fit_rate, 6),
                treatment_fit_rate=round(trt_fit_rate, 6),
                control_alter_rate=round(ctrl_alter_rate, 6),
                treatment_alter_rate=round(trt_alter_rate, 6),
                relative_fit_uplift=0.0,
                absolute_alter_diff=round(trt_alter_rate - ctrl_alter_rate, 6),
                welch_z=0.0,
                ece_score=round(compute_ece_score(combined_probs, combined_labels), 6),
                brier_score=round(compute_brier_score(combined_probs, combined_labels), 6),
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

        combined_probs = [*control.predicted_probs, *treatment.predicted_probs]
        combined_labels = [*control.actual_labels, *treatment.actual_labels]
        ece_val = compute_ece_score(combined_probs, combined_labels)
        brier_val = compute_brier_score(combined_probs, combined_labels)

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
