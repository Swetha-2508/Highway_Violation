"""End-to-end VisionGuard traffic processing pipeline."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from config.settings import Settings, get_settings
from visionguard.anpr import ANPRProcessor
from visionguard.detector_tracker import (
    DetectorBackend,
    VehicleTrackerManager,
    YOLOv8ByteTrackBackend,
)
from visionguard.evidence import EvidenceGenerator
from visionguard.lane_analyzer import LaneAnalyzer, road_config_from_dict
from visionguard.models import (
    FrameAnalysisResult,
    FramePacket,
    RoadGeometryConfig,
    TrackedVehicle,
    ViolationEvent,
)
from visionguard.storage import LocalRepository, StorageManager, SupabaseRepository
from visionguard.video_processor import VideoProcessor, open_browser_video_writer


def create_storage_manager(settings: Settings | None = None) -> StorageManager:
    """Factory creating LocalRepository + optional SupabaseRepository."""
    cfg = settings or get_settings()
    local_repo = LocalRepository(cfg.sqlite_db_path)
    supabase_repo = None
    if cfg.has_supabase_config:
        try:
            supabase_repo = SupabaseRepository(
                url=cfg.supabase_url,
                key=cfg.supabase_key,
                bucket=cfg.supabase_bucket,
            )
        except Exception:
            supabase_repo = None
    return StorageManager(local_repo=local_repo, supabase_repo=supabase_repo)


class VisionGuardPipeline:
    """Orchestrates video ingestion, YOLOv8n+ByteTrack, lane analysis, violations, ANPR, evidence, and Supabase."""

    def __init__(
        self,
        settings: Settings | None = None,
        road_config: RoadGeometryConfig | None = None,
        detector_backend: DetectorBackend | None = None,
        storage_manager: StorageManager | None = None,
        anpr_processor: ANPRProcessor | None = None,
        confidence: float | None = None,
        anpr_interval_frames: int = 8,
    ) -> None:
        self.settings = settings or get_settings()
        self.anpr_interval_frames = max(1, anpr_interval_frames)

        if road_config is None:
            presets = self.settings.load_lane_presets()
            default_preset = presets.get("default_highway", {})
            road_config = road_config_from_dict(default_preset, auto_detect_lanes=False)

        if detector_backend is None:
            detector_backend = YOLOv8ByteTrackBackend(
                model_path=self.settings.active_vehicle_model,
                confidence=confidence or self.settings.detection_confidence,
                iou=self.settings.detection_iou,
                tracker_config=self.settings.tracker_config,
                is_custom_model=self.settings.has_custom_model,
            )

        self.tracker_manager = VehicleTrackerManager(backend=detector_backend)
        self.lane_analyzer = LaneAnalyzer(road_config=road_config)
        self.violation_detector = __import__(
            "visionguard.violation_detector", fromlist=["ViolationDetector"]
        ).ViolationDetector(
            cooldown_seconds=self.settings.violation_cooldown_seconds,
            emergency_dwell_seconds=self.settings.emergency_dwell_seconds,
            wrong_way_min_displacement_px=self.settings.wrong_way_min_displacement_px,
            wrong_way_confirm_frames=self.settings.wrong_way_confirm_frames,
        )
        self.anpr = anpr_processor or ANPRProcessor(
            plate_model_path=self.settings.plate_model_path,
            enabled=self.settings.anpr_enabled,
        )
        self.evidence = EvidenceGenerator(
            evidence_dir=self.settings.evidence_dir,
            pre_seconds=self.settings.pre_violation_seconds,
            post_seconds=self.settings.post_violation_seconds,
        )
        self.storage = storage_manager or create_storage_manager(self.settings)

        self._recent_violator_ids: dict[int, float] = {}
        self._violator_labels: dict[int, str] = {}
        self._session_violation_counts: dict[str, int] = {}
        self._session_lane_counts: dict[str, set[int]] = {}
        self._track_violation_events: dict[int, list[ViolationEvent]] = {}
        self._processed_count: int = 0

    def reset_state(self) -> None:
        self.tracker_manager.reset()
        self.violation_detector.reset()
        self._recent_violator_ids.clear()
        self._violator_labels.clear()
        self._session_violation_counts.clear()
        self._session_lane_counts.clear()
        self._track_violation_events.clear()
        self._processed_count = 0

    def process_packet(
        self,
        packet: FramePacket,
        video_processor: VideoProcessor | None = None,
        source_name: str = "default_camera",
        source_type: str = "video",
    ) -> FrameAnalysisResult:
        """Run the full VisionGuard analysis stack on one FramePacket."""
        t0 = time.perf_counter()
        self._processed_count += 1
        frame = packet.processed_frame

        # 1. Vehicle Detection & ByteTrack Tracking
        tracked = self.tracker_manager.update(
            frame, frame_idx=packet.frame_idx, timestamp_sec=packet.video_timestamp_sec
        )

        # 2. Lane Detection & Movement Analysis
        lane_analysis = self.lane_analyzer.analyze(frame, tracked)
        for tv in tracked:
            if tv.current_lane_id:
                self._session_lane_counts.setdefault(tv.current_lane_id, set()).add(
                    tv.track_id
                )

        # 3. Run ANPR immediately for unrecognized vehicles large enough to read, then refine periodically
        if self.anpr.enabled:
            anpr_frame, scale_x, scale_y = self._resolve_anpr_source(packet, frame)
            for tv in tracked:
                bw = tv.bbox[2] - tv.bbox[0]
                if bw < 50:
                    continue
                prev_plate = tv.best_plate_number
                prev_conf = tv.best_plate_confidence
                if (
                    tv.best_plate_number == "UNKNOWN" and self._processed_count % 3 == 1
                ) or (
                    self._processed_count % self.anpr_interval_frames == 0
                    and tv.best_plate_confidence < 0.75
                ):
                    scaled_bbox = self._scale_bbox(tv.bbox, scale_x, scale_y)
                    self.anpr.enrich_tracked_vehicle(anpr_frame, tv, bbox=scaled_bbox)
                    if (
                        tv.best_plate_number != "UNKNOWN"
                        and (tv.best_plate_number != prev_plate or tv.best_plate_confidence > prev_conf + 0.05)
                        and tv.track_id in self._track_violation_events
                    ):
                        for past_ev in self._track_violation_events[tv.track_id]:
                            past_ev.plate_number = tv.best_plate_number
                            past_ev.plate_confidence = tv.best_plate_confidence
                            if tv.best_plate_crop is not None and past_ev.plate_image_path is None:
                                p_path = self.evidence.plates_dir / f"{past_ev.violation_id}_plate.jpg"
                                cv2.imwrite(str(p_path), tv.best_plate_crop)
                                past_ev.plate_image_path = str(p_path)
                            self.storage.save_violation(past_ev)

        # 4. Traffic Violation Detection
        candidates = self.violation_detector.detect(
            tracked_vehicles=tracked,
            lane_analyzer=self.lane_analyzer,
            lane_analysis=lane_analysis,
            timestamp=packet.timestamp,
            video_timestamp_sec=packet.video_timestamp_sec,
            frame_idx=packet.frame_idx,
        )

        # 5. Annotate frame with lanes + tracks + trajectories
        annotated = self._annotate_frame(
            frame=frame,
            tracked=tracked,
            lane_analysis=lane_analysis,
            packet=packet,
            violating_track_ids={c.track_id for c in candidates},
        )
        if video_processor is not None:
            video_processor.push_to_buffer(
                packet.frame_idx, annotated, packet.video_timestamp_sec
            )

        # 6. ANPR enrichment + Evidence Generation + Supabase Storage for confirmed violations
        track_lookup = {tv.track_id: tv for tv in tracked}
        new_events: list[ViolationEvent] = []
        anpr_frame, scale_x, scale_y = self._resolve_anpr_source(packet, frame)
        for cand in candidates:
            tv = track_lookup[cand.track_id]
            self._recent_violator_ids[tv.track_id] = packet.video_timestamp_sec
            self._violator_labels[tv.track_id] = cand.violation_type.display_name
            if self.anpr.enabled and tv.best_plate_number == "UNKNOWN":
                self.anpr.enrich_tracked_vehicle(
                    anpr_frame, tv, bbox=self._scale_bbox(tv.bbox, scale_x, scale_y)
                )

            event = self.evidence.create_evidence(
                annotated_frame=annotated,
                candidate=cand,
                tracked_vehicle=tv,
                video_processor=video_processor,
                source_name=source_name,
                source_type=source_type,
                fps=packet.fps,
            )
            self.storage.save_violation(event)
            self._track_violation_events.setdefault(tv.track_id, []).append(event)
            self._session_violation_counts[event.violation_type] = (
                self._session_violation_counts.get(event.violation_type, 0) + 1
            )
            new_events.append(event)

        if video_processor is not None:
            self.evidence.update_pending_clips(
                video_processor, packet.video_timestamp_sec, force=False
            )

        elapsed = max(time.perf_counter() - t0, 1e-4)
        return FrameAnalysisResult(
            frame_idx=packet.frame_idx,
            timestamp=packet.timestamp,
            video_timestamp_sec=packet.video_timestamp_sec,
            annotated_frame=annotated,
            tracked_vehicles=tracked,
            lane_analysis=lane_analysis,
            new_violations=new_events,
            vehicle_counts_by_class=self.tracker_manager.get_vehicle_counts_by_class(),
            total_unique_vehicles=self.tracker_manager.total_unique_vehicles,
            processing_fps=1.0 / elapsed,
        )

    @staticmethod
    def _resolve_anpr_source(
        packet: FramePacket, processed_frame: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        """Prefer raw high-resolution frame for ANPR crops when larger than processed frame."""
        raw = packet.raw_frame
        ph, pw = processed_frame.shape[:2]
        if raw is not None and raw.size > 0:
            rh, rw = raw.shape[:2]
            if rw > pw or rh > ph:
                return raw, rw / max(1, pw), rh / max(1, ph)
        return processed_frame, 1.0, 1.0

    @staticmethod
    def _scale_bbox(
        bbox: tuple[int, int, int, int], scale_x: float, scale_y: float
    ) -> tuple[int, int, int, int]:
        if scale_x == 1.0 and scale_y == 1.0:
            return bbox
        return (
            int(round(bbox[0] * scale_x)),
            int(round(bbox[1] * scale_y)),
            int(round(bbox[2] * scale_x)),
            int(round(bbox[3] * scale_y)),
        )

    def _annotate_frame(
        self,
        frame: np.ndarray,
        tracked: list[TrackedVehicle],
        lane_analysis: Any,
        packet: FramePacket,
        violating_track_ids: set[int],
    ) -> np.ndarray:
        canvas = self.lane_analyzer.draw_overlay(frame, lane_analysis)
        h, w = canvas.shape[:2]

        for tv in tracked:
            x1, y1, x2, y2 = tv.bbox
            is_violator = (
                tv.track_id in violating_track_ids
                or tv.track_id in self._violator_labels
                or tv.track_id in self._recent_violator_ids
            )
            color = (0, 0, 255) if is_violator else (34, 197, 94)
            if is_violator:
                tint = canvas.copy()
                cv2.rectangle(tint, (x1, y1), (x2, y2), (0, 0, 255), -1)
                canvas = cv2.addWeighted(tint, 0.18, canvas, 0.82, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3 if is_violator else 2)

            # Trajectory polyline
            if len(tv.trajectory) >= 2:
                pts = np.array(
                    [[int(p.bottom_x), int(p.bottom_y)] for p in tv.trajectory[-25:]],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)

            label_parts = [f"#{tv.track_id} {tv.class_name}"]
            if tv.best_plate_number != "UNKNOWN":
                label_parts.append(f"[{tv.best_plate_number}]")
            if is_violator:
                v_label = self._violator_labels.get(tv.track_id, "VIOLATION")
                label_parts.append(f"VIOLATION: {v_label}")
            label = " ".join(label_parts)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ly = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, ly - th - 8), (x1 + tw + 10, ly), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # HUD strip
        cv2.rectangle(canvas, (0, 0), (w, 32), (15, 23, 42), -1)
        total_v = sum(self._session_violation_counts.values())
        hud = (
            f"VisionGuard | {packet.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')} | "
            f"Active: {len(tracked)} | Unique: {self.tracker_manager.total_unique_vehicles} | "
            f"Violations: {total_v}"
        )
        cv2.putText(
            canvas,
            hud,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def process_video_file(
        self,
        video_path: Path,
        output_video_path: Path | None = None,
        source_name: str | None = None,
        frame_skip: int = 1,
        max_frames: int | None = None,
        progress_callback: Callable[[int, int, FrameAnalysisResult], None] | None = None,
    ) -> dict[str, Any]:
        """Process an entire recorded highway video and return session summary + violations."""
        self.reset_state()
        session_id = f"SES-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        src_name = source_name or video_path.name
        started_at = datetime.now(timezone.utc).isoformat()

        writer: cv2.VideoWriter | None = None
        all_violations: list[ViolationEvent] = []
        frames_processed = 0
        fps_samples: list[float] = []
        last_ts = 0.0

        try:
            with VideoProcessor(
                source=str(video_path),
                target_width=self.settings.target_width,
                target_height=self.settings.target_height,
                frame_skip=frame_skip,
                buffer_seconds=max(
                    self.settings.pre_violation_seconds + self.settings.post_violation_seconds + 1.0,
                    4.0,
                ),
            ) as vp:
                total_est = max(1, vp.total_frames // max(1, frame_skip))
                if output_video_path is not None:
                    out_fps = max(5.0, min(60.0, vp.fps / max(1, frame_skip)))
                    writer = open_browser_video_writer(
                        output_video_path,
                        out_fps,
                        (self.settings.target_width, self.settings.target_height),
                    )

                for packet in vp.iter_frames(max_frames=max_frames):
                    result = self.process_packet(
                        packet,
                        video_processor=vp,
                        source_name=src_name,
                        source_type="video",
                    )
                    frames_processed += 1
                    last_ts = packet.video_timestamp_sec
                    fps_samples.append(result.processing_fps)
                    all_violations.extend(result.new_violations)

                    if writer is not None and writer.isOpened():
                        writer.write(result.annotated_frame)

                    if progress_callback is not None:
                        progress_callback(frames_processed, total_est, result)

                self.evidence.update_pending_clips(vp, last_ts, force=True)
        finally:
            if writer is not None:
                writer.release()

        session_record = {
            "session_id": session_id,
            "source_name": src_name,
            "source_type": "video",
            "started_at": started_at,
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "frames_processed": frames_processed,
            "total_vehicles": self.tracker_manager.total_unique_vehicles,
            "total_violations": len(all_violations),
            "vehicle_counts": self.tracker_manager.get_vehicle_counts_by_class(),
            "violation_counts": dict(self._session_violation_counts),
            "lane_counts": {k: len(v) for k, v in self._session_lane_counts.items()},
            "avg_fps": round(sum(fps_samples) / max(1, len(fps_samples)), 2),
            "metadata": {
                "output_video_path": str(output_video_path) if output_video_path else None
            },
        }
        self.storage.save_traffic_session(session_record)
        return {
            "session": session_record,
            "violations": [v.to_dict() for v in all_violations],
            "output_video_path": str(output_video_path) if output_video_path else None,
        }
