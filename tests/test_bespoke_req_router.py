"""Unit tests for bespoke_req_router."""

from __future__ import annotations

import unittest

from tailor_fit_ab.bespoke_req_router.contracts import (
    FlightWindow,
    RequestValidationError,
    detect_flight_overlaps,
    is_within_half_open,
    parse_utc_epoch,
)
from tailor_fit_ab.bespoke_req_router.service import (
    BespokeRequestRouter,
    parse_fit_measurement,
    scrub_tailor_text,
    sha256_bucket,
)


class TestBespokeReqRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.router = BespokeRequestRouter(modulo=10000)
        self.flights = [
            FlightWindow(
                exp_id="EXP_SAVILE_ARMHOLE_V2",
                layer_id="layer_shoulder_pad",
                exclusivity_domain="dom_upper_block_core",
                start_utc="2026-12-01T00:00:00Z",
                end_utc="2026-12-31T00:00:00Z",
                traffic_bps=5000,
                salt="salt_armhole_2026",
                variants=("control_classic", "high_armhole_taper"),
                pattern_block="BLK_HIGH_ARMHOLE_SLIM",
                priority_rank=90,
                layer_weight=0.85,
                is_orthogonal=False,
            ),
            FlightWindow(
                exp_id="EXP_DROP_WAIST_TAPER_V3",
                layer_id="layer_drop_taper",
                exclusivity_domain="dom_torso_drop_layer",
                start_utc="2026-12-01T00:00:00Z",
                end_utc="2026-12-31T00:00:00Z",
                traffic_bps=6000,
                salt="salt_drop_v3",
                variants=("std_drop", "sculpted_waist"),
                pattern_block="BLK_DROP_SUPPRESSION",
                priority_rank=80,
                layer_weight=0.78,
                is_orthogonal=True,
            ),
        ]

    def test_dirty_measurement_normalization_bom_zero_width_fullwidth(self) -> None:
        raw_id, flags = scrub_tailor_text("\ufeffORD\u200b-００１")
        self.assertEqual(raw_id, "ORD-001")
        self.assertIn("STRIPPED_BOM", flags)
        self.assertIn("STRIPPED_ZERO_WIDTH", flags)
        self.assertIn("NFKC_NORMALIZED", flags)

        measurement, m_flags = parse_fit_measurement(
            {
                "chest_cm": "１０２．５cm",
                "waist_cm": "８６．０cm",
                "shoulder_slope_deg": "+2.4°",
                "posture_code": "standard",
                "garment_cut": "savile_row",
                "canvas_grade": "full_canvas",
            }
        )
        self.assertAlmostEqual(measurement.chest_cm, 102.5)
        self.assertAlmostEqual(measurement.waist_cm, 86.0)
        self.assertAlmostEqual(measurement.drop_cm, 16.5)
        self.assertAlmostEqual(measurement.shoulder_slope_deg, 2.4)
        self.assertEqual(measurement.posture_code, "STANDARD")
        self.assertIn("NFKC_NORMALIZED", m_flags)

    def test_utc_half_open_window_and_overlap(self) -> None:
        ep_z = parse_utc_epoch("2026-12-10T00:00:00Z")
        ep_plus8 = parse_utc_epoch("2026-12-10T08:00:00+08:00")
        self.assertEqual(ep_z, ep_plus8)

        start = parse_utc_epoch("2026-12-01T00:00:00Z")
        end = parse_utc_epoch("2026-12-31T00:00:00Z")
        self.assertTrue(is_within_half_open(start, start, end))
        self.assertFalse(is_within_half_open(end, start, end))

        contiguous_a = FlightWindow(
            exp_id="EXP_A",
            layer_id="layer_lapel",
            exclusivity_domain="dom_lapel",
            start_utc="2026-12-01T00:00:00Z",
            end_utc="2026-12-10T00:00:00Z",
            traffic_bps=5000,
            salt="s1",
            variants=("a", "b"),
        )
        contiguous_b = FlightWindow(
            exp_id="EXP_B",
            layer_id="layer_lapel",
            exclusivity_domain="dom_lapel",
            start_utc="2026-12-10T08:00:00+08:00",
            end_utc="2026-12-20T00:00:00Z",
            traffic_bps=5000,
            salt="s2",
            variants=("a", "b"),
        )
        self.assertEqual(detect_flight_overlaps([contiguous_a, contiguous_b]), [])

        overlapping_c = FlightWindow(
            exp_id="EXP_C",
            layer_id="layer_lapel",
            exclusivity_domain="dom_lapel",
            start_utc="2026-12-09T18:00:00Z",
            end_utc="2026-12-15T00:00:00Z",
            traffic_bps=5000,
            salt="s3",
            variants=("a", "b"),
        )
        issues = detect_flight_overlaps([contiguous_a, overlapping_c])
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].scope_key, "dom_lapel")

    def test_deterministic_sha256_salted_bucketing(self) -> None:
        slot_1 = sha256_bucket("FTR-SH-019:ORD-1001", "salt_armhole_2026", 10000)
        slot_2 = sha256_bucket("FTR-SH-019:ORD-1001", "salt_armhole_2026", 10000)
        slot_other_salt = sha256_bucket("FTR-SH-019:ORD-1001", "salt_drop_v3", 10000)
        self.assertEqual(slot_1, slot_2)
        self.assertNotEqual(slot_1, slot_other_salt)

    def test_route_request_excludes_end_boundary(self) -> None:
        req = {
            "order_id": "ORD-BOUND-1",
            "fitter_id": "FTR-SH-019",
            "timestamp": "2026-12-31T00:00:00Z",
            "chest_cm": 100.0,
            "waist_cm": 85.0,
        }
        ticket = self.router.route_request(req, self.flights)
        self.assertEqual(ticket.assignments, ())

    def test_route_request_assigns_active_orthogonal_layers(self) -> None:
        req = {
            "order_id": "ORD-ACTIVE-88",
            "fitter_id": "FTR-BJ-044",
            "timestamp": "2026-12-15T12:00:00+08:00",
            "chest_cm": 104.0,
            "waist_cm": 88.0,
            "shoulder_slope_deg": 1.8,
        }
        ticket = self.router.route_request(req, self.flights)
        self.assertEqual(len(ticket.assignments), 2)
        self.assertAlmostEqual(ticket.measurement.drop_cm, 16.0)

    def test_invalid_measurement_raises_validation_error(self) -> None:
        with self.assertRaises(RequestValidationError):
            parse_fit_measurement({"chest_cm": 250.0, "waist_cm": 90.0})
        with self.assertRaises(RequestValidationError):
            parse_fit_measurement({"chest_cm": "bad_value", "waist_cm": 85.0})


if __name__ == "__main__":
    unittest.main()
