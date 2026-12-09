"""Treatment vs control uplift and alteration guardrail evaluation package."""

from tailor_fit_ab.tailor_uplift_eval.contracts import (
    CohortOutcome,
    UpliftBatch,
    UpliftReport,
    UpliftValidationError,
)
from tailor_fit_ab.tailor_uplift_eval.service import (
    CohortAggregate,
    TailorUpliftEvaluator,
    compute_brier_score,
    compute_ece_score,
)

__all__ = [
    "CohortAggregate",
    "CohortOutcome",
    "TailorUpliftEvaluator",
    "UpliftBatch",
    "UpliftReport",
    "UpliftValidationError",
    "compute_brier_score",
    "compute_ece_score",
]
