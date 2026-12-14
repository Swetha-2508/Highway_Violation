"""Traffic violation detection: wrong-way driving, solid-line crossing, emergency-lane misuse."""

from __future__ import annotations

import math
from datetime import datetime

from visionguard.lane_analyzer import LaneAnalyzer
from visionguard.models import (
    LaneAnalysisResult,
    TrackedVehicle,
    ViolationCandidate,
    ViolationType,
)


def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if closed 2D line segments p1-p2 and q1-q2 intersect properly."""
    # Quick bounding-box rejection
    if (
        max(p1[0], p2[0]) < min(q1[0], q2[0])
        or max(q1[0], q2[0]) < min(p1[0], p2[0])
        or max(p1[1], p2[1]) < min(q1[1], q2[1])
        or max(q1[1], q2[1]) < min(p1[1], p2[1])
    ):
        return False

    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    if d1 == 0 and _on_segment(q1, q2, p1):
        return True
    if d2 == 0 and _on_segment(q1, q2, p2):
        return True
    if d3 == 0 and _on_segment(p1, p2, q1):
        return True
    if d4 == 0 and _on_segment(p1, p2, q2):
        return True
    return False


def _on_segment(
    a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]
) -> bool:
    return (
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


class ViolationDetector:
    """Evaluates tracked vehicles against lane geometry to detect traffic violations."""

    def __init__(
        self,
        cooldown_seconds: float = 10.0,
        emergency_dwell_seconds: float = 1.0,
        wrong_way_min_displacement_px: float = 24.0,
        wrong_way_confirm_frames: int = 3,
        wrong_way_cos_threshold: float = -0.35,
        solid_line_min_step_px: float = 3.0,
    ) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.emergency_dwell_seconds = emergency_dwell_seconds
        self.wrong_way_min_displacement_px = wrong_way_min_displacement_px
        self.wrong_way_confirm_frames = wrong_way_confirm_frames
        self.wrong_way_cos_threshold = wrong_way_cos_threshold
        self.solid_line_min_step_px = solid_line_min_step_px

        # (track_id, ViolationType) -> last video_timestamp_sec triggered
        self._last_triggered: dict[tuple[int, ViolationType], float] = {}

    def reset(self) -> None:
        self._last_triggered.clear()

    def _can_trigger(
        self, track_id: int, vtype: ViolationType, video_ts: float
    ) -> bool:
        key = (track_id, vtype)
        last_ts = self._last_triggered.get(key)
        if last_ts is not None and (video_ts - last_ts) < self.cooldown_seconds:
            return False
        self._last_triggered[key] = video_ts
        return True

    def detect(
        self,
        tracked_vehicles: list[TrackedVehicle],
        lane_analyzer: LaneAnalyzer,
        lane_analysis: LaneAnalysisResult,
        timestamp: datetime,
        video_timestamp_sec: float,
        frame_idx: int,
    ) -> list[ViolationCandidate]:
        """Run all three violation checks on every active tracked vehicle."""
        candidates: list[ViolationCandidate] = []

        for tv in tracked_vehicles:
            lane_id = lane_analysis.vehicle_lanes.get(tv.track_id)
            lane = lane_analyzer.get_lane_by_id(lane_id)

            # 1. Wrong-way driving
            ww = self._check_wrong_way(
                tv, lane.expected_direction if lane else None, video_timestamp_sec
            )
            if ww is not None and self._can_trigger(
                tv.track_id, ViolationType.WRONG_WAY, video_timestamp_sec
            ):
                candidates.append(
                    ViolationCandidate(
                        track_id=tv.track_id,
                        vehicle_type=tv.class_name,
                        violation_type=ViolationType.WRONG_WAY,
                        confidence=tv.confidence,
                        lane_id=lane_id,
                        bbox=tv.bbox,
                        speed_px_per_sec=tv.speed_px_per_sec,
                        timestamp=timestamp,
                        video_timestamp_sec=video_timestamp_sec,
                        frame_idx=frame_idx,
                        details=ww,
                    )
                )

            # 2. Solid-line crossing
            sl = self._check_solid_line_crossing(tv, lane_analysis.solid_lines_px)
            if sl is not None and self._can_trigger(
                tv.track_id, ViolationType.SOLID_LINE, video_timestamp_sec
            ):
                candidates.append(
                    ViolationCandidate(
                        track_id=tv.track_id,
                        vehicle_type=tv.class_name,
                        violation_type=ViolationType.SOLID_LINE,
                        confidence=tv.confidence,
                        lane_id=lane_id,
                        bbox=tv.bbox,
                        speed_px_per_sec=tv.speed_px_per_sec,
                        timestamp=timestamp,
                        video_timestamp_sec=video_timestamp_sec,
                        frame_idx=frame_idx,
                        details=sl,
                    )
                )

            # 3. Emergency-lane misuse
            em = self._check_emergency_lane(
                tv, lane.is_emergency if lane else False, video_timestamp_sec
            )
            if em is not None and self._can_trigger(
                tv.track_id, ViolationType.EMERGENCY_LANE, video_timestamp_sec
            ):
                candidates.append(
                    ViolationCandidate(
                        track_id=tv.track_id,
                        vehicle_type=tv.class_name,
                        violation_type=ViolationType.EMERGENCY_LANE,
                        confidence=tv.confidence,
                        lane_id=lane_id,
                        bbox=tv.bbox,
                        speed_px_per_sec=tv.speed_px_per_sec,
                        timestamp=timestamp,
                        video_timestamp_sec=video_timestamp_sec,
                        frame_idx=frame_idx,
                        details=em,
                    )
                )

        return candidates

    def _check_wrong_way(
        self,
        tv: TrackedVehicle,
        expected_direction: tuple[float, float] | None,
        video_timestamp_sec: float,
    ) -> dict[str, float] | None:
        if expected_direction is None or len(tv.trajectory) < 3:
            tv.wrong_way_streak = 0
            return None

        p_end = tv.trajectory[-1]
        dx = 0.0
        dy = 0.0
        disp = 0.0
        for window in (5, 10):
            lookback = min(len(tv.trajectory) - 1, window)
            p_start = tv.trajectory[-1 - lookback]
            dx = p_end.bottom_x - p_start.bottom_x
            dy = p_end.bottom_y - p_start.bottom_y
            disp = math.hypot(dx, dy)
            if disp >= self.wrong_way_min_displacement_px:
                break
        if disp < self.wrong_way_min_displacement_px:
            return None

        ex, ey = expected_direction
        emag = math.hypot(ex, ey)
        if emag < 1e-6:
            return None

        cos_sim = (dx * ex + dy * ey) / (disp * emag)
        if cos_sim < self.wrong_way_cos_threshold:
            tv.wrong_way_streak += 1
        else:
            tv.wrong_way_streak = 0

        if tv.wrong_way_streak >= self.wrong_way_confirm_frames:
            return {
                "cosine_similarity": round(cos_sim, 3),
                "displacement_px": round(disp, 1),
                "confirm_streak": tv.wrong_way_streak,
                "video_timestamp_sec": round(video_timestamp_sec, 2),
            }
        return None

    def _check_solid_line_crossing(
        self,
        tv: TrackedVehicle,
        solid_lines_px: dict[str, list[tuple[int, int]]],
    ) -> dict[str, str] | None:
        if len(tv.trajectory) < 2 or not solid_lines_px:
            return None

        p_prev = tv.trajectory[-2]
        p_curr = tv.trajectory[-1]
        step_dist = math.hypot(
            p_curr.bottom_x - p_prev.bottom_x, p_curr.bottom_y - p_prev.bottom_y
        )
        if step_dist < self.solid_line_min_step_px:
            return None

        seg_a = (p_prev.bottom_x, p_prev.bottom_y)
        seg_b = (p_curr.bottom_x, p_curr.bottom_y)

        for line_id, pts in solid_lines_px.items():
            for idx in range(len(pts) - 1):
                q1 = (float(pts[idx][0]), float(pts[idx][1]))
                q2 = (float(pts[idx + 1][0]), float(pts[idx + 1][1]))
                if segments_intersect(seg_a, seg_b, q1, q2):
                    return {"crossed_line_id": line_id}
        return None

    def _check_emergency_lane(
        self,
        tv: TrackedVehicle,
        in_emergency: bool,
        video_timestamp_sec: float,
    ) -> dict[str, float] | None:
        if not in_emergency:
            tv.in_emergency_lane = False
            tv.emergency_entry_sec = None
            return None

        if not tv.in_emergency_lane or tv.emergency_entry_sec is None:
            tv.in_emergency_lane = True
            tv.emergency_entry_sec = video_timestamp_sec
            return None

        dwell = video_timestamp_sec - tv.emergency_entry_sec
        if dwell >= self.emergency_dwell_seconds:
            return {"emergency_dwell_sec": round(dwell, 2)}
        return None
