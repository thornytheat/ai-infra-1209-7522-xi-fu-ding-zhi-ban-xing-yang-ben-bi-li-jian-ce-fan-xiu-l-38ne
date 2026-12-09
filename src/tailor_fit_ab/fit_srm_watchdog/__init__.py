"""Sample Ratio Mismatch (SRM) and Welford alteration telemetry watchdog."""

from tailor_fit_ab.fit_srm_watchdog.contracts import (
    SrmBucketObservation,
    SrmValidationError,
    SrmVerdict,
    TelemetrySummary,
    WelfordRunningState,
)
from tailor_fit_ab.fit_srm_watchdog.service import (
    FitSrmWatchdog,
    chi_square_survival_pvalue,
    welford_reduce,
)

__all__ = [
    "FitSrmWatchdog",
    "SrmBucketObservation",
    "SrmValidationError",
    "SrmVerdict",
    "TelemetrySummary",
    "WelfordRunningState",
    "chi_square_survival_pvalue",
    "welford_reduce",
]
