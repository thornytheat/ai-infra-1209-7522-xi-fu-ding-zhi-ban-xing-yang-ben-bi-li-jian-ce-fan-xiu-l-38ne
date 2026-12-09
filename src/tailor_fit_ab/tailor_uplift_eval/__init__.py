"""Treatment vs control uplift and alteration guardrail evaluation package."""

from tailor_fit_ab.tailor_uplift_eval.contracts import (
    CohortOutcome,
    UpliftReport,
    UpliftValidationError,
)
from tailor_fit_ab.tailor_uplift_eval.service import (
    TailorUpliftEvaluator,
    compute_brier_score,
    compute_ece_score,
)

__all__ = [
    "CohortOutcome",
    "TailorUpliftEvaluator",
    "UpliftReport",
    "UpliftValidationError",
    "compute_brier_score",
    "compute_ece_score",
]
