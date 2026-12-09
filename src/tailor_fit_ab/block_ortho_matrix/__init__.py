"""Orthogonal and mutually exclusive pattern-block arbitration package."""

from tailor_fit_ab.block_ortho_matrix.contracts import (
    ArbitrationConflict,
    LayerCandidate,
    MatrixArbitrationError,
    MatrixDecision,
)
from tailor_fit_ab.block_ortho_matrix.service import (
    BlockOrthoMatrix,
    build_candidates_from_dicts,
    candidate_total_order_key,
)

__all__ = [
    "ArbitrationConflict",
    "BlockOrthoMatrix",
    "LayerCandidate",
    "MatrixArbitrationError",
    "MatrixDecision",
    "build_candidates_from_dicts",
    "candidate_total_order_key",
]
