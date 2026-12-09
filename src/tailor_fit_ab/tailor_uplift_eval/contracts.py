"""Contracts for bespoke fit uplift and alteration guardrail evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class UpliftValidationError(ValueError):
    """Raised when uplift cohort metrics violate domain constraints."""


@dataclass(frozen=True)
class CohortOutcome:
    cohort_name: str
    fit_successes: int
    alterations: int
    total_orders: int
    predicted_probs: tuple[float, ...] = ()
    actual_labels: tuple[int, ...] = ()

    def validate(self) -> None:
        if not self.cohort_name.strip():
            raise UpliftValidationError("cohort_name must be non-empty")
        if self.total_orders < 0 or self.fit_successes < 0 or self.alterations < 0:
            raise UpliftValidationError(
                f"Cohort {self.cohort_name} counts cannot be negative"
            )
        if self.fit_successes > self.total_orders or self.alterations > self.total_orders:
            raise UpliftValidationError(
                f"Cohort {self.cohort_name} successes/alterations exceed total_orders"
            )
        if len(self.predicted_probs) != len(self.actual_labels):
            raise UpliftValidationError(
                f"Cohort {self.cohort_name} predicted_probs and actual_labels length mismatch"
            )
        for prob in self.predicted_probs:
            if not (0.0 <= float(prob) <= 1.0):
                raise UpliftValidationError(
                    f"Cohort {self.cohort_name} probability out of [0, 1]: {prob}"
                )
        for lbl in self.actual_labels:
            if lbl not in (0, 1):
                raise UpliftValidationError(
                    f"Cohort {self.cohort_name} actual label must be 0 or 1: {lbl}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_name": self.cohort_name,
            "fit_successes": self.fit_successes,
            "alterations": self.alterations,
            "total_orders": self.total_orders,
            "predicted_probs": list(self.predicted_probs),
            "actual_labels": list(self.actual_labels),
        }


@dataclass(frozen=True)
class UpliftBatch:
    """A chunked evaluation payload that may arrive out of order or with empty shards.

    Each shard is validated independently; an empty shard (zero orders, no
    samples) is an accepted no-op so that chunk boundaries never change the
    final verdict.
    """

    control_shards: tuple[CohortOutcome, ...]
    treatment_shards: tuple[CohortOutcome, ...]
    control_name: str = "control"
    treatment_name: str = "treatment"

    def validate(self) -> None:
        if not isinstance(self.control_shards, (tuple, list)) or not isinstance(
            self.treatment_shards, (tuple, list)
        ):
            raise UpliftValidationError("UpliftBatch shards must be sequences")
        if not isinstance(self.control_name, str) or not self.control_name.strip():
            raise UpliftValidationError("control_name must be non-empty")
        if not isinstance(self.treatment_name, str) or not self.treatment_name.strip():
            raise UpliftValidationError("treatment_name must be non-empty")
        for shard in (*self.control_shards, *self.treatment_shards):
            shard.validate()


@dataclass(frozen=True)
class UpliftReport:
    status_code: str
    control_fit_rate: float
    treatment_fit_rate: float
    control_alter_rate: float
    treatment_alter_rate: float
    relative_fit_uplift: float
    absolute_alter_diff: float
    welch_z: float
    ece_score: float
    brier_score: float
    guardrail_passed: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "control_fit_rate": self.control_fit_rate,
            "treatment_fit_rate": self.treatment_fit_rate,
            "control_alter_rate": self.control_alter_rate,
            "treatment_alter_rate": self.treatment_alter_rate,
            "relative_fit_uplift": self.relative_fit_uplift,
            "absolute_alter_diff": self.absolute_alter_diff,
            "welch_z": self.welch_z,
            "ece_score": self.ece_score,
            "brier_score": self.brier_score,
            "guardrail_passed": self.guardrail_passed,
            "warnings": list(self.warnings),
        }
