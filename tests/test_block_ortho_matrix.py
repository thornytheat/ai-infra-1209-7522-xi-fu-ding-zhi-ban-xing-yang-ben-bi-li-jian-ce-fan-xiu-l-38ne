"""Unit tests for block_ortho_matrix."""

from __future__ import annotations

import unittest

from tailor_fit_ab.block_ortho_matrix.contracts import (
    LayerCandidate,
    MatrixArbitrationError,
)
from tailor_fit_ab.block_ortho_matrix.service import (
    BlockOrthoMatrix,
    build_candidates_from_dicts,
)


class TestBlockOrthoMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = BlockOrthoMatrix()
        self.candidates = [
            LayerCandidate("EXP_LOW", "layer_shoulder", "dom_upper", "BLK_CORP", 70, 0.95, False, "hash_v1"),
            LayerCandidate("EXP_HIGH_TIE_B", "layer_shoulder", "dom_upper", "BLK_SAVILE", 90, 0.60, False, "hash_v1"),
            LayerCandidate("EXP_HIGH_TIE_A", "layer_shoulder", "dom_upper", "BLK_NEAPOLITAN", 90, 0.85, False, "hash_v1"),
            LayerCandidate("EXP_ORTHO_DROP", "layer_drop", "dom_drop", "BLK_TAPER", 80, 0.70, True, "hash_v1"),
        ]

    def test_arbitration_order_invariant(self) -> None:
        dec_forward = self.matrix.arbitrate(self.candidates, config_hash="hash_v1")
        self.matrix.invalidate_cache("hash_v1")
        dec_reversed = self.matrix.arbitrate(list(reversed(self.candidates)), config_hash="hash_v1")
        self.matrix.invalidate_cache("hash_v1")
        rotated = [self.candidates[2], self.candidates[0], self.candidates[3], self.candidates[1]]
        dec_rotated = self.matrix.arbitrate(rotated, config_hash="hash_v1")

        self.assertEqual(dec_forward.order_invariant_digest, dec_reversed.order_invariant_digest)
        self.assertEqual(dec_forward.order_invariant_digest, dec_rotated.order_invariant_digest)
        winners = {cand.exp_id for cand in dec_forward.selected_candidates}
        self.assertEqual(winners, {"EXP_HIGH_TIE_A", "EXP_ORTHO_DROP"})

    def test_tie_break_uses_weight_then_exp_id(self) -> None:
        tied = [
            LayerCandidate("EXP_BETA", "layer_lapel", "dom_lapel", "BLK_B", 90, 0.80, False),
            LayerCandidate("EXP_ALPHA", "layer_lapel", "dom_lapel", "BLK_A", 90, 0.80, False),
        ]
        dec = self.matrix.arbitrate(tied, config_hash="hash_tie")
        self.assertEqual(dec.selected_candidates[0].exp_id, "EXP_ALPHA")
        self.assertEqual(dec.conflicts[0].suppressed_exp_ids, ("EXP_BETA",))

    def test_orthogonal_layers_coexist_with_mutex_domain(self) -> None:
        dec = self.matrix.arbitrate(self.candidates, config_hash="hash_v1")
        self.assertEqual(dec.orthogonal_layer_count, 1)
        self.assertEqual(dec.mutex_domain_count, 1)
        self.assertEqual(len(dec.selected_candidates), 2)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        first = self.matrix.arbitrate(self.candidates, config_hash="hash_v1")
        second = self.matrix.arbitrate(self.candidates, config_hash="hash_v1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        cleared = self.matrix.invalidate_cache("hash_v2")
        self.assertEqual(cleared, 1)
        third = self.matrix.arbitrate(self.candidates, config_hash="hash_v2")
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "hash_v2")

    def test_duplicate_exp_id_emits_warning(self) -> None:
        dup_list = [self.candidates[0], self.candidates[0], self.candidates[3]]
        dec = self.matrix.arbitrate(dup_list, config_hash="hash_dup")
        self.assertIn("DUPLICATE_EXP_ID:EXP_LOW", dec.warnings)

    def test_invalid_candidate_rejected(self) -> None:
        with self.assertRaises(MatrixArbitrationError):
            build_candidates_from_dicts(
                [
                    {
                        "exp_id": "EXP_BAD",
                        "layer_id": "layer_x",
                        "exclusivity_domain": "dom_x",
                        "pattern_block": "BLK_X",
                        "priority_rank": 10,
                        "layer_weight": -0.5,
                    }
                ]
            )


if __name__ == "__main__":
    unittest.main()
