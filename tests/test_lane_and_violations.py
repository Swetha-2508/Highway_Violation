"""Unit tests for lane detection, spatial assignment, and traffic violation logic."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

import cv2
import numpy as np

from visionguard.lane_analyzer import LaneAnalyzer
from visionguard.models import (
    LaneZone,
    RoadGeometryConfig,
    SolidLine,
    TrackedVehicle,
    TrajectoryPoint,
    ViolationType,
)
from visionguard.violation_detector import ViolationDetector, segments_intersect


def _sample_road_config(auto_detect: bool = False) -> RoadGeometryConfig:
    return RoadGeometryConfig(
        name="Test Highway",
        lanes=[
            LaneZone(
                lane_id="lane_1",
                label="Lane 1",
                polygon=[(0.10, 0.20), (0.45, 0.20), (0.45, 0.95), (0.10, 0.95)],
                expected_direction=(0.0, 1.0),
                is_emergency=False,
            ),
            LaneZone(
                lane_id="lane_2",
                label="Lane 2",
                polygon=[(0.45, 0.20), (0.75, 0.20), (0.75, 0.95), (0.45, 0.95)],
                expected_direction=(0.0, 1.0),
                is_emergency=False,
            ),
            LaneZone(
                lane_id="emergency_lane",
                label="Emergency Lane",
                polygon=[(0.75, 0.20), (0.95, 0.20), (0.95, 0.95), (0.75, 0.95)],
                expected_direction=(0.0, 1.0),
                is_emergency=True,
            ),
        ],
        solid_lines=[
            SolidLine(
                line_id="divider_1_2",
                label="Solid Divider",
                points=[(0.45, 0.20), (0.45, 0.95)],
            )
        ],
        auto_detect_lanes=auto_detect,
    )


def _make_tracked_vehicle(
    track_id: int,
    bottom_points: list[tuple[float, float]],
    fps: float = 10.0,
) -> TrackedVehicle:
    traj = []
    for idx, (bx, by) in enumerate(bottom_points):
        traj.append(
            TrajectoryPoint(
                x=bx,
                y=by - 30,
                bottom_x=bx,
                bottom_y=by,
                timestamp_sec=idx / fps,
                frame_idx=idx,
            )
        )
    bx_last, by_last = bottom_points[-1]
    return TrackedVehicle(
        track_id=track_id,
        class_name="car",
        confidence=0.9,
        bbox=(int(bx_last - 30), int(by_last - 60), int(bx_last + 30), int(by_last)),
        first_seen_sec=0.0,
        last_seen_sec=(len(bottom_points) - 1) / fps,
        trajectory=traj,
    )


class TestLaneAndViolations(unittest.TestCase):
    def test_segments_intersect(self) -> None:
        self.assertTrue(segments_intersect((0, 0), (10, 10), (0, 10), (10, 0)))
        self.assertFalse(segments_intersect((0, 0), (4, 0), (5, -1), (5, 1)))

    def test_opencv_lane_marking_detection(self) -> None:
        frame = np.full((720, 1280, 3), (50, 50, 50), dtype=np.uint8)
        cv2.line(frame, (520, 280), (450, 700), (255, 255, 255), 8)
        cv2.line(frame, (900, 280), (960, 700), (0, 220, 255), 8)

        analyzer = LaneAnalyzer(_sample_road_config(auto_detect=True))
        result = analyzer.analyze(frame, [])
        self.assertGreaterEqual(len(result.detected_lines_px), 1)

    def test_wrong_way_driving_detection(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        analyzer = LaneAnalyzer(_sample_road_config())
        detector = ViolationDetector(
            wrong_way_min_displacement_px=30.0,
            wrong_way_confirm_frames=3,
        )

        points = [(300.0, 620.0 - i * 18.0) for i in range(12)]
        tv = _make_tracked_vehicle(10, points)

        triggered = []
        for step in range(4, len(points) + 1):
            tv_step = _make_tracked_vehicle(10, points[:step])
            tv.trajectory = tv_step.trajectory
            tv.bbox = tv_step.bbox
            tv.last_seen_sec = tv_step.last_seen_sec
            la = analyzer.analyze(frame, [tv])
            cands = detector.detect(
                [tv],
                analyzer,
                la,
                datetime.now(timezone.utc),
                tv.last_seen_sec,
                step,
            )
            triggered.extend(cands)

        self.assertTrue(
            any(c.violation_type == ViolationType.WRONG_WAY for c in triggered)
        )

    def test_solid_line_crossing_detection(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        analyzer = LaneAnalyzer(_sample_road_config())
        detector = ViolationDetector()

        tv = _make_tracked_vehicle(22, [(550.0, 400.0), (605.0, 420.0)])
        la = analyzer.analyze(frame, [tv])
        cands = detector.detect(
            [tv], analyzer, la, datetime.now(timezone.utc), 0.1, 1
        )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].violation_type, ViolationType.SOLID_LINE)
        self.assertEqual(cands[0].details["crossed_line_id"], "divider_1_2")

    def test_emergency_lane_misuse_detection(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        analyzer = LaneAnalyzer(_sample_road_config())
        detector = ViolationDetector(emergency_dwell_seconds=1.0)

        tv = _make_tracked_vehicle(33, [(1050.0, 350.0)])
        la = analyzer.analyze(frame, [tv])
        cands_entry = detector.detect(
            [tv], analyzer, la, datetime.now(timezone.utc), 1.0, 10
        )
        self.assertEqual(cands_entry, [])

        cands_dwell = detector.detect(
            [tv], analyzer, la, datetime.now(timezone.utc), 2.2, 22
        )
        self.assertTrue(
            any(c.violation_type == ViolationType.EMERGENCY_LANE for c in cands_dwell)
        )


if __name__ == "__main__":
    unittest.main()
