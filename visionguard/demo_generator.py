"""Synthetic highway video generator for demos and automated integration tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SimulatedVehicle:
    """Scripted vehicle trajectory for synthetic highway demo generation."""

    track_id: int
    class_name: str
    plate: str
    color: tuple[int, int, int]
    waypoints: list[tuple[float, float]]  # normalized (x, y) at t=0..1
    width_px: int = 86
    height_px: int = 110


def _interpolate_pos(
    waypoints: list[tuple[float, float]], t: float
) -> tuple[float, float]:
    if len(waypoints) == 1:
        return waypoints[0]
    scaled = max(0.0, min(1.0, t)) * (len(waypoints) - 1)
    idx = min(int(scaled), len(waypoints) - 2)
    frac = scaled - idx
    x = waypoints[idx][0] + (waypoints[idx + 1][0] - waypoints[idx][0]) * frac
    y = waypoints[idx][1] + (waypoints[idx + 1][1] - waypoints[idx][1]) * frac
    return (x, y)


def default_demo_vehicles() -> list[SimulatedVehicle]:
    """Vehicles covering normal driving + all three violation categories."""
    return [
        # 1. Compliant vehicle moving downward in Lane 2
        SimulatedVehicle(
            track_id=1,
            class_name="car",
            plate="MH12AB1234",
            color=(210, 140, 40),
            waypoints=[(0.56, 0.22), (0.56, 0.90)],
        ),
        # 2. Wrong-way vehicle moving UPWARD in Lane 1 (expected downward)
        SimulatedVehicle(
            track_id=2,
            class_name="car",
            plate="KA05CD5678",
            color=(60, 70, 220),
            waypoints=[(0.24, 0.90), (0.24, 0.24)],
        ),
        # 3. Solid-line crossing vehicle drifting from Lane 1 across solid_center into Lane 2
        SimulatedVehicle(
            track_id=3,
            class_name="truck",
            plate="DL01EF9012",
            color=(180, 180, 190),
            waypoints=[(0.26, 0.26), (0.34, 0.50), (0.50, 0.72), (0.56, 0.90)],
            width_px=96,
            height_px=130,
        ),
        # 4. Emergency-lane misuse driving along emergency shoulder
        SimulatedVehicle(
            track_id=4,
            class_name="bus",
            plate="TN09XY4321",
            color=(40, 180, 220),
            waypoints=[(0.84, 0.24), (0.86, 0.88)],
            width_px=96,
            height_px=135,
        ),
    ]


def generate_demo_highway_video(
    output_path: Path,
    duration_sec: float = 6.0,
    fps: int = 20,
    width: int = 1280,
    height: int = 720,
) -> tuple[Path, list[dict[str, object]]]:
    """Render a synthetic highway video and return (video_path, per_frame_ground_truth)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(10, int(duration_sec * fps))
    vehicles = default_demo_vehicles()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    ground_truth: list[dict[str, object]] = []
    try:
        for f_idx in range(total_frames):
            t = f_idx / max(1, total_frames - 1)
            frame = np.full((height, width, 3), (48, 52, 56), dtype=np.uint8)

            # Sky / horizon backdrop
            cv2.rectangle(frame, (0, 0), (width, int(height * 0.20)), (110, 130, 145), -1)

            # Grass verges
            cv2.fillPoly(
                frame,
                [np.array([[0, int(height * 0.20)], [int(width * 0.14), int(height * 0.20)], [int(width * 0.04), height], [0, height]], dtype=np.int32)],
                (55, 105, 55),
            )
            cv2.fillPoly(
                frame,
                [np.array([[int(width * 0.92), int(height * 0.20)], [width, int(height * 0.20)], [width, height], [int(width * 0.98), height]], dtype=np.int32)],
                (55, 105, 55),
            )

            # Road markings matching config/lanes_default.json -> default_highway
            cv2.line(frame, (int(width * 0.42), int(height * 0.20)), (int(width * 0.36), height), (235, 235, 235), 4)
            cv2.line(frame, (int(width * 0.72), int(height * 0.20)), (int(width * 0.74), height), (0, 215, 255), 5)

            frame_dets: list[dict[str, object]] = []
            for v in vehicles:
                nx, ny = _interpolate_pos(v.waypoints, t)
                cx = int(nx * width)
                cy = int(ny * height)
                x1 = max(0, cx - v.width_px // 2)
                y1 = max(0, cy - v.height_px // 2)
                x2 = min(width - 1, cx + v.width_px // 2)
                y2 = min(height - 1, cy + v.height_px // 2)

                # Draw vehicle body + windshield + license plate
                cv2.rectangle(frame, (x1, y1), (x2, y2), v.color, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), 2)
                cv2.rectangle(
                    frame,
                    (x1 + 10, y1 + 16),
                    (x2 - 10, y1 + int((y2 - y1) * 0.42)),
                    (35, 45, 55),
                    -1,
                )
                # White license plate rectangle at lower front/rear
                px1 = x1 + 10
                px2 = x2 - 10
                py1 = max(y1 + 10, y2 - 24)
                py2 = y2 - 6
                cv2.rectangle(frame, (px1, py1), (px2, py2), (245, 245, 245), -1)
                cv2.putText(
                    frame,
                    v.plate,
                    (px1 + 3, py2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (15, 15, 15),
                    1,
                    cv2.LINE_AA,
                )

                frame_dets.append(
                    {
                        "track_id": v.track_id,
                        "class_name": v.class_name,
                        "plate": v.plate,
                        "bbox": (x1, y1, x2, y2),
                    }
                )

            writer.write(frame)
            ground_truth.append({"frame_idx": f_idx, "detections": frame_dets})
    finally:
        writer.release()

    return output_path, ground_truth
