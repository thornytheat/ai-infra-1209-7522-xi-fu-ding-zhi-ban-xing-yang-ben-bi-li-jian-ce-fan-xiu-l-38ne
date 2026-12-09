"""tailor_fit_ab: Bespoke suit pattern orthogonal A/B routing and alteration breaker."""

from tailor_fit_ab.pipeline import TailorFitOrchestrator, load_json_resource
from tailor_fit_ab.suit_wal_store import (
    RevisionConflictError,
    StorageContractError,
    SuitWalStore,
)

__version__ = "0.1.0"

__all__ = [
    "RevisionConflictError",
    "StorageContractError",
    "SuitWalStore",
    "TailorFitOrchestrator",
    "__version__",
    "load_json_resource",
]
