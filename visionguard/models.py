"""Shared data structures and domain models for VisionGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ViolationType(str, Enum):
    """Supported traffic violation categories."""

    WRONG_WAY = "wrong_way_driving"
    SOLID_LINE = "solid_line_crossing"
    EMERGENCY_LANE = "emergency_lane_misuse"

    @property
    def display_name(self) -> str:
        mapping = {
            ViolationType.WRONG_WAY: "Wrong-Way Driving",
            ViolationType.SOLID_LINE: "Solid-Line Crossing",
            ViolationType.EMERGENCY_LANE: "Emergency-Lane Misuse",
        }
        return mapping[self]


@dataclass
class VehicleDetection:
    """Single-frame vehicle detection from YOLOv8n."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))


@dataclass
class TrajectoryPoint:
    """Spatiotemporal point along a tracked vehicle's path."""

    x: float
    y: float
    bottom_x: float
    bottom_y: float
    timestamp_sec: float
    frame_idx: int


@dataclass
class TrackedVehicle:
    """Persistent tracked vehicle state managed across frames via ByteTrack."""

    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    first_seen_sec: float
    last_seen_sec: float
    trajectory: list[TrajectoryPoint] = field(default_factory=list)
    velocity: tuple[float, float] = (0.0, 0.0)  # (vx, vy) px/sec
    speed_px_per_sec: float = 0.0
    current_lane_id: str | None = None
    in_emergency_lane: bool = False
    emergency_entry_sec: float | None = None
    wrong_way_streak: int = 0
    best_plate_number: str = "UNKNOWN"
    best_plate_confidence: float = 0.0
    best_plate_crop: Any = None
    plate_votes: dict[str, list[float]] = field(default_factory=dict)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))


@dataclass
class LaneZone:
    """Normalized or pixel-space road lane polygon with expected traffic direction."""

    lane_id: str
    label: str
    polygon: list[tuple[float, float]]  # normalized (0..1) or pixel coordinates
    expected_direction: tuple[float, float] = (0.0, 1.0)
    is_emergency: bool = False


@dataclass
class SolidLine:
    """Solid road marking line that vehicles must not cross."""

    line_id: str
    label: str
    points: list[tuple[float, float]]  # [(x1, y1), (x2, y2), ...]


@dataclass
class RoadGeometryConfig:
    """Collection of lanes and solid lines for a camera or video feed."""

    name: str = "Default Road"
    lanes: list[LaneZone] = field(default_factory=list)
    solid_lines: list[SolidLine] = field(default_factory=list)
    auto_detect_lanes: bool = False
    show_overlay: bool = True


@dataclass
class LaneAnalysisResult:
    """Per-frame lane geometry and per-vehicle spatial status."""

    detected_lines_px: list[tuple[int, int, int, int]] = field(default_factory=list)
    lanes_px: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    solid_lines_px: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    vehicle_lanes: dict[int, str | None] = field(default_factory=dict)
    vehicle_directions: dict[int, tuple[float, float]] = field(default_factory=dict)


@dataclass
class ViolationCandidate:
    """Violation detected before ANPR/evidence enrichment."""

    track_id: int
    vehicle_type: str
    violation_type: ViolationType
    confidence: float
    lane_id: str | None
    bbox: tuple[int, int, int, int]
    speed_px_per_sec: float
    timestamp: datetime
    video_timestamp_sec: float
    frame_idx: int
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ViolationEvent:
    """Fully enriched violation event with ANPR and evidence artifacts."""

    violation_id: str
    vehicle_id: int
    vehicle_type: str
    violation_type: str
    plate_number: str = "UNKNOWN"
    plate_confidence: float = 0.0
    lane_id: str | None = None
    source_name: str = "default_camera"
    source_type: str = "video"
    confidence: float = 0.0
    speed_px_per_sec: float = 0.0
    detected_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    video_timestamp_sec: float = 0.0
    image_path: str | None = None
    clip_path: str | None = None
    plate_image_path: str | None = None
    image_url: str | None = None
    clip_url: str | None = None
    plate_image_url: str | None = None
    bbox: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    review_status: str = "unverified"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON/Supabase-compatible dictionary."""
        return {
            "violation_id": self.violation_id,
            "vehicle_id": int(self.vehicle_id),
            "vehicle_type": self.vehicle_type,
            "violation_type": self.violation_type,
            "plate_number": self.plate_number,
            "plate_confidence": float(self.plate_confidence),
            "lane_id": self.lane_id,
            "source_name": self.source_name,
            "source_type": self.source_type,
            "confidence": float(self.confidence),
            "speed_px_per_sec": float(self.speed_px_per_sec),
            "detected_at": self.detected_at,
            "video_timestamp_sec": float(self.video_timestamp_sec),
            "image_path": self.image_path,
            "clip_path": self.clip_path,
            "plate_image_path": self.plate_image_path,
            "image_url": self.image_url,
            "clip_url": self.clip_url,
            "plate_image_url": self.plate_image_url,
            "bbox": list(self.bbox),
            "metadata": dict(self.metadata),
            "review_status": self.review_status,
        }


@dataclass
class FramePacket:
    """Processed frame emitted by VideoProcessor."""

    frame_idx: int
    raw_frame: Any
    processed_frame: Any
    timestamp: datetime
    video_timestamp_sec: float
    fps: float


@dataclass
class FrameAnalysisResult:
    """Complete output from VisionGuardPipeline for one frame."""

    frame_idx: int
    timestamp: datetime
    video_timestamp_sec: float
    annotated_frame: Any
    tracked_vehicles: list[TrackedVehicle]
    lane_analysis: LaneAnalysisResult
    new_violations: list[ViolationEvent]
    vehicle_counts_by_class: dict[str, int]
    total_unique_vehicles: int
    processing_fps: float
