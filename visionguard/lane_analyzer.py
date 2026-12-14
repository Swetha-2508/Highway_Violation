"""Lane detection (OpenCV + configurable zones) and movement direction analysis."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from visionguard.models import (
    LaneAnalysisResult,
    LaneZone,
    RoadGeometryConfig,
    SolidLine,
    TrackedVehicle,
)


def _to_pixel_points(
    points: list[tuple[float, float]], width: int, height: int
) -> list[tuple[int, int]]:
    """Convert normalized (0..1) or absolute pixel points into integer pixel coordinates."""
    px_pts: list[tuple[int, int]] = []
    for x, y in points:
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            px_pts.append((int(round(x * width)), int(round(y * height))))
        else:
            px_pts.append((int(round(x)), int(round(y))))
    return px_pts


def road_config_from_dict(data: dict[str, Any], auto_detect_lanes: bool = False) -> RoadGeometryConfig:
    """Parse a preset dictionary (from lanes_default.json) into RoadGeometryConfig."""
    lanes = [
        LaneZone(
            lane_id=str(item["lane_id"]),
            label=str(item.get("label", item["lane_id"])),
            polygon=[tuple(pt) for pt in item["polygon"]],
            expected_direction=tuple(item.get("expected_direction", [0.0, 1.0])),
            is_emergency=bool(item.get("is_emergency", False)),
        )
        for item in data.get("lanes", [])
    ]
    solid_lines = [
        SolidLine(
            line_id=str(item["line_id"]),
            label=str(item.get("label", item["line_id"])),
            points=[tuple(pt) for pt in item["points"]],
        )
        for item in data.get("solid_lines", [])
    ]
    return RoadGeometryConfig(
        name=str(data.get("name", "Configured Road")),
        lanes=lanes,
        solid_lines=solid_lines,
        auto_detect_lanes=auto_detect_lanes,
        show_overlay=bool(data.get("show_overlay", True)),
    )


def infer_video_flow_direction(
    video_path: Any, model: Any = None
) -> tuple[float, float]:
    """Infer dominant traffic direction (or painted horizontal one-way arrow) for an uploaded video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return (0.0, 1.0)

    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    starts = [int(nf * frac) for frac in (0.1, 0.4, 0.7)] if nf > 12 else [0]
    vx_sum = 0.0
    vy_sum = 0.0
    first_frame: np.ndarray | None = None
    first_boxes: list[tuple[int, int, int, int]] = []

    try:
        for s_idx in starts:
            prev_pts: list[tuple[float, float]] = []
            for off in (0, 4, 8):
                idx = min(max(0, s_idx + off), max(0, nf - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frm = cap.read()
                if not ok:
                    continue
                frm = cv2.resize(frm, (1280, 720))
                is_first = first_frame is None
                if is_first:
                    first_frame = frm
                if model is not None:
                    res = model.predict(frm, imgsz=320, conf=0.35, verbose=False)[0]
                    if is_first and res.boxes is not None:
                        first_boxes = [
                            (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
                            for b in res.boxes.xyxy
                        ]
                    cur_pts = (
                        [
                            ((float(b[0]) + float(b[2])) / 2.0, float(b[3]))
                            for b in res.boxes.xyxy
                        ]
                        if res.boxes is not None
                        else []
                    )
                    if prev_pts and cur_pts:
                        for cx, cy in cur_pts:
                            best_d, dx, dy = min(
                                (
                                    ((cx - px) ** 2 + (cy - py) ** 2, cx - px, cy - py)
                                    for px, py in prev_pts
                                ),
                                key=lambda item: item[0],
                            )
                            if 9.0 < best_d < 3600.0:
                                vx_sum += dx
                                vy_sum += dy
                    prev_pts = cur_pts
    finally:
        cap.release()

    arrow_dir: tuple[float, float] | None = None
    if first_frame is not None:
        gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        fh, fw = gray.shape
        y0 = int(fh * 0.20)
        y1 = int(fh * 0.44)
        _, mask = cv2.threshold(gray[y0:y1, :], 185, 255, cv2.THRESH_BINARY)
        # Mask out detected vehicles so white cars/glare cannot be mistaken for road arrows
        for bx1, by1, bx2, by2 in first_boxes:
            ry1 = max(0, by1 - y0 - 6)
            ry2 = min(mask.shape[0], by2 - y0 + 6)
            rx1 = max(0, bx1 - 6)
            rx2 = min(mask.shape[1], bx2 + 6)
            if ry2 > ry1 and rx2 > rx1:
                mask[ry1:ry2, rx1:rx2] = 0
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:12]:
            area = cv2.contourArea(cnt)
            if 350 <= area <= fw * fh * 0.03:
                x, y, cw, ch = cv2.boundingRect(cnt)
                if cw / max(1, ch) >= 3.2 and cw >= 95:
                    sub = mask[y : y + ch, x : x + cw]
                    lh = int(np.count_nonzero(np.any(sub[:, : cw // 3] > 0, axis=1)))
                    rh = int(np.count_nonzero(np.any(sub[:, -cw // 3 :] > 0, axis=1)))
                    if lh > rh * 1.25:
                        arrow_dir = (-1.0, 0.0)
                        break
                    if rh > lh * 1.25:
                        arrow_dir = (1.0, 0.0)
                        break

    if arrow_dir is not None and abs(vy_sum) < 120.0:
        return arrow_dir
    if abs(vy_sum) >= abs(vx_sum) * 1.25 and abs(vy_sum) > 25.0:
        return (0.0, 1.0) if vy_sum > 0 else (0.0, -1.0)
    if arrow_dir is not None:
        return arrow_dir
    if abs(vx_sum) > 25.0:
        return (1.0, 0.0) if vx_sum > 0 else (-1.0, 0.0)
    return (-1.0, 0.0)


class LaneAnalyzer:
    """Detects lane markings via OpenCV and maps vehicles to lanes and flow directions."""

    def __init__(self, road_config: RoadGeometryConfig) -> None:
        self.road_config = road_config
        self._smoothed_detected_lines: list[tuple[int, int, int, int]] = []

    def update_config(self, road_config: RoadGeometryConfig) -> None:
        self.road_config = road_config

    def detect_lane_markings_opencv(
        self, frame: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        """Extract road lane line segments in lower ROI using HLS masking + Canny + HoughLinesP."""
        h, w = frame.shape[:2]
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)

        # White and yellow lane line masks
        white_mask = cv2.inRange(hls, np.array([0, 190, 0]), np.array([180, 255, 255]))
        yellow_mask = cv2.inRange(hls, np.array([15, 80, 80]), np.array([40, 255, 255]))
        combined = cv2.bitwise_or(white_mask, yellow_mask)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        masked_gray = cv2.bitwise_and(gray, gray, mask=combined)
        blurred = cv2.GaussianBlur(masked_gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        # Focus on road region (lower 65% of image)
        roi_mask = np.zeros_like(edges)
        roi_poly = np.array(
            [[(0, h), (int(w * 0.08), int(h * 0.35)), (int(w * 0.92), int(h * 0.35)), (w, h)]],
            dtype=np.int32,
        )
        cv2.fillPoly(roi_mask, roi_poly, 255)
        cropped_edges = cv2.bitwise_and(edges, roi_mask)

        raw_lines = cv2.HoughLinesP(
            cropped_edges,
            rho=2,
            theta=np.pi / 180,
            threshold=45,
            minLineLength=max(35, int(h * 0.06)),
            maxLineGap=40,
        )

        segments: list[tuple[int, int, int, int]] = []
        if raw_lines is not None:
            for line in np.asarray(raw_lines).reshape(-1, 4):
                x1, y1, x2, y2 = (int(v) for v in line)
                dx = x2 - x1
                dy = y2 - y1
                if abs(dx) < 1e-3:
                    slope = 999.0
                else:
                    slope = dy / dx
                # Ignore nearly horizontal lines (horizon, crosswalks, bumpers)
                if abs(slope) < 0.35:
                    continue
                segments.append((x1, y1, x2, y2))

        if segments:
            self._smoothed_detected_lines = segments[:24]
        return list(self._smoothed_detected_lines)

    def analyze(
        self, frame: np.ndarray, tracked_vehicles: list[TrackedVehicle]
    ) -> LaneAnalysisResult:
        """Compute pixel-space lanes, solid lines, and per-vehicle lane assignments."""
        h, w = frame.shape[:2]
        detected_lines = (
            self.detect_lane_markings_opencv(frame)
            if self.road_config.auto_detect_lanes
            else []
        )

        lanes_px: dict[str, list[tuple[int, int]]] = {}
        for lane in self.road_config.lanes:
            lanes_px[lane.lane_id] = _to_pixel_points(lane.polygon, w, h)

        solid_lines_px: dict[str, list[tuple[int, int]]] = {}
        for sline in self.road_config.solid_lines:
            solid_lines_px[sline.line_id] = _to_pixel_points(sline.points, w, h)

        vehicle_lanes: dict[int, str | None] = {}
        vehicle_directions: dict[int, tuple[float, float]] = {}

        for tv in tracked_vehicles:
            bx, by = tv.bottom_center
            assigned_lane: str | None = None
            for lane in self.road_config.lanes:
                poly_np = np.array(lanes_px[lane.lane_id], dtype=np.int32)
                if cv2.pointPolygonTest(poly_np, (float(bx), float(by)), False) >= 0:
                    assigned_lane = lane.lane_id
                    break
            tv.current_lane_id = assigned_lane
            vehicle_lanes[tv.track_id] = assigned_lane

            vx, vy = tv.velocity
            mag = math.hypot(vx, vy)
            vehicle_directions[tv.track_id] = (vx / mag, vy / mag) if mag > 1e-3 else (0.0, 0.0)

        return LaneAnalysisResult(
            detected_lines_px=detected_lines,
            lanes_px=lanes_px,
            solid_lines_px=solid_lines_px,
            vehicle_lanes=vehicle_lanes,
            vehicle_directions=vehicle_directions,
        )

    def get_lane_by_id(self, lane_id: str | None) -> LaneZone | None:
        if lane_id is None:
            return None
        for lane in self.road_config.lanes:
            if lane.lane_id == lane_id:
                return lane
        return None

    def draw_overlay(
        self, frame: np.ndarray, analysis: LaneAnalysisResult
    ) -> np.ndarray:
        """Render lane polygons, emergency lane shading, direction arrows, and solid lines."""
        if not self.road_config.show_overlay:
            return frame.copy()
        overlay = frame.copy()
        output = frame.copy()

        for lane in self.road_config.lanes:
            pts = analysis.lanes_px.get(lane.lane_id)
            if not pts or len(pts) < 3:
                continue
            poly = np.array(pts, dtype=np.int32)
            if lane.is_emergency:
                color = (0, 140, 255)  # Amber/Orange for emergency shoulder
                alpha = 0.22
            else:
                color = (40, 180, 99)  # Calm green tint for regular lanes
                alpha = 0.12

            cv2.fillPoly(overlay, [poly], color)
            cv2.polylines(output, [poly], True, color, 2)

            # Label and expected flow arrow at centroid
            cx = int(sum(p[0] for p in pts) / len(pts))
            cy = int(sum(p[1] for p in pts) / len(pts))
            cv2.putText(
                output,
                lane.label,
                (max(10, cx - 55), max(25, cy - 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            dx, dy = lane.expected_direction
            norm = math.hypot(dx, dy) or 1.0
            ax = int(cx + (dx / norm) * 35)
            ay = int(cy + (dy / norm) * 35)
            cv2.arrowedLine(output, (cx, cy), (ax, ay), (255, 255, 255), 2, tipLength=0.35)
            output = cv2.addWeighted(overlay, alpha, output, 1.0 - alpha, 0)
            overlay = output.copy()

        # Draw solid road lines in distinct red-yellow warning style
        for sline in self.road_config.solid_lines:
            pts = analysis.solid_lines_px.get(sline.line_id, [])
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32)
                cv2.polylines(output, [arr], False, (0, 215, 255), 3, cv2.LINE_AA)

        # Draw auto-detected OpenCV Hough lines if enabled
        for x1, y1, x2, y2 in analysis.detected_lines_px:
            cv2.line(output, (x1, y1), (x2, y2), (255, 190, 0), 2, cv2.LINE_AA)

        return output
