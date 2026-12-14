"""Automatic evidence snapshot, plate crop, and violation video clip generator."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from visionguard.models import TrackedVehicle, ViolationCandidate, ViolationEvent, ViolationType
from visionguard.video_processor import VideoProcessor, open_browser_video_writer

logger = logging.getLogger("visionguard.evidence")


@dataclass
class PendingClipJob:
    """Tracks a recently triggered violation waiting for post-violation frames."""

    violation_id: str
    clip_path: Path
    start_sec: float
    end_sec: float
    fps: float
    finalized: bool = False


class EvidenceGenerator:
    """Creates annotated violation images, plate crops, and pre/post-violation MP4 clips."""

    def __init__(
        self,
        evidence_dir: Path,
        pre_seconds: float = 2.0,
        post_seconds: float = 2.0,
    ) -> None:
        self.evidence_dir = evidence_dir
        self.images_dir = evidence_dir / "images"
        self.clips_dir = evidence_dir / "clips"
        self.plates_dir = evidence_dir / "plates"
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds

        for d in (self.images_dir, self.clips_dir, self.plates_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._pending_clips: list[PendingClipJob] = []

    @staticmethod
    def build_violation_id(candidate: ViolationCandidate) -> str:
        stamp = candidate.timestamp.strftime("%Y%m%d-%H%M%S")
        short = uuid.uuid4().hex[:6].upper()
        return f"VG-{stamp}-{short}"

    @staticmethod
    def render_violation_snapshot(
        frame: np.ndarray,
        candidate: ViolationCandidate,
        plate_number: str,
        source_name: str,
    ) -> np.ndarray:
        """Draw crisp red violation highlight and evidence metadata banner onto frame."""
        img = frame.copy()
        h, w = img.shape[:2]
        x1, y1, x2, y2 = candidate.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        badge = f"{candidate.violation_type.display_name.upper()} | ID:{candidate.track_id}"
        if plate_number != "UNKNOWN":
            badge += f" | {plate_number}"

        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top_y = max(th + 10, y1)
        cv2.rectangle(
            img, (x1, top_y - th - 10), (min(w - 1, x1 + tw + 12), top_y), (0, 0, 220), -1
        )
        cv2.putText(
            img,
            badge,
            (x1 + 6, top_y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Top metadata bar
        cv2.rectangle(img, (0, 0), (w, 34), (15, 23, 42), -1)
        header = (
            f"VisionGuard Evidence | {source_name} | "
            f"{candidate.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')} | "
            f"Vehicle: {candidate.vehicle_type} | Plate: {plate_number}"
        )
        cv2.putText(
            img,
            header,
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
        return img

    @staticmethod
    def write_video_clip(
        frames: list[np.ndarray], output_path: Path, fps: float
    ) -> bool:
        """Write a sequence of BGR frames to a browser-playable MP4 clip."""
        if not frames:
            return False
        h, w = frames[0].shape[:2]
        writer = open_browser_video_writer(output_path, fps, (w, h))
        if not writer.isOpened():
            return False
        try:
            for frm in frames:
                if frm.shape[:2] != (h, w):
                    frm = cv2.resize(frm, (w, h))
                writer.write(frm)
        finally:
            writer.release()
        return output_path.exists() and output_path.stat().st_size > 0

    def create_evidence(
        self,
        annotated_frame: np.ndarray,
        candidate: ViolationCandidate,
        tracked_vehicle: TrackedVehicle,
        video_processor: VideoProcessor | None,
        source_name: str,
        source_type: str,
        fps: float = 25.0,
    ) -> ViolationEvent:
        """Persist violation image, plate crop, and initial evidence video clip."""
        violation_id = self.build_violation_id(candidate)
        plate_num = tracked_vehicle.best_plate_number
        plate_conf = tracked_vehicle.best_plate_confidence

        snapshot = self.render_violation_snapshot(
            annotated_frame, candidate, plate_num, source_name
        )
        image_path = self.images_dir / f"{violation_id}.jpg"
        cv2.imwrite(str(image_path), snapshot, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        plate_image_path: Path | None = None
        if tracked_vehicle.best_plate_crop is not None:
            p_path = self.plates_dir / f"{violation_id}_plate.jpg"
            cv2.imwrite(str(p_path), tracked_vehicle.best_plate_crop)
            plate_image_path = p_path

        clip_path = self.clips_dir / f"{violation_id}.mp4"
        clip_saved = False
        if video_processor is not None:
            start_sec = max(0.0, candidate.video_timestamp_sec - self.pre_seconds)
            end_sec = candidate.video_timestamp_sec + self.post_seconds
            buffered = video_processor.get_buffered_frames(start_sec, end_sec)
            if not buffered:
                buffered = [snapshot]
            clip_saved = self.write_video_clip(buffered, clip_path, fps)
            if self.post_seconds > 0:
                self._pending_clips.append(
                    PendingClipJob(
                        violation_id=violation_id,
                        clip_path=clip_path,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        fps=fps,
                    )
                )
        else:
            clip_saved = self.write_video_clip([snapshot], clip_path, fps)

        return ViolationEvent(
            violation_id=violation_id,
            vehicle_id=candidate.track_id,
            vehicle_type=candidate.vehicle_type,
            violation_type=candidate.violation_type.value,
            plate_number=plate_num,
            plate_confidence=plate_conf,
            lane_id=candidate.lane_id,
            source_name=source_name,
            source_type=source_type,
            confidence=candidate.confidence,
            speed_px_per_sec=candidate.speed_px_per_sec,
            detected_at=candidate.timestamp.isoformat(),
            video_timestamp_sec=candidate.video_timestamp_sec,
            image_path=str(image_path),
            clip_path=str(clip_path) if clip_saved else None,
            plate_image_path=str(plate_image_path) if plate_image_path else None,
            bbox=list(candidate.bbox),
            metadata=dict(candidate.details),
        )

    def update_pending_clips(
        self, video_processor: VideoProcessor, current_video_ts: float, force: bool = False
    ) -> list[str]:
        """Finalize clips once post-violation buffer window has elapsed (or force at stream end)."""
        finalized_ids: list[str] = []
        remaining: list[PendingClipJob] = []
        for job in self._pending_clips:
            if force or current_video_ts >= job.end_sec:
                frames = video_processor.get_buffered_frames(job.start_sec, job.end_sec)
                if frames:
                    self.write_video_clip(frames, job.clip_path, job.fps)
                job.finalized = True
                finalized_ids.append(job.violation_id)
            else:
                remaining.append(job)
        self._pending_clips = remaining
        return finalized_ids
