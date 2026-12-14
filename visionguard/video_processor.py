"""OpenCV video ingestion, preprocessing, timestamping, and rolling frame buffer."""

from __future__ import annotations

import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from visionguard.models import FramePacket


class VideoProcessor:
    """Handles live cameras, IP/RTSP streams, and recorded highway video files."""

    def __init__(
        self,
        source: str | int,
        target_width: int = 1280,
        target_height: int = 720,
        enhance_contrast: bool = False,
        frame_skip: int = 1,
        buffer_seconds: float = 4.0,
    ) -> None:
        self.source = source
        self.target_width = target_width
        self.target_height = target_height
        self.enhance_contrast = enhance_contrast
        self.frame_skip = max(1, int(frame_skip))
        self.buffer_seconds = buffer_seconds

        self.cap: cv2.VideoCapture | None = None
        self.fps: float = 25.0
        self.total_frames: int = 0
        self.is_live: bool = False
        self._start_wall_time: float = 0.0
        self._frame_buffer: deque[tuple[int, np.ndarray, float]] = deque(maxlen=150)

    @staticmethod
    def parse_source(raw_source: str | int) -> tuple[str | int, str]:
        """Parse user input into OpenCV source and source_type ('camera'|'stream'|'video')."""
        if isinstance(raw_source, int):
            return raw_source, "camera"
        text = str(raw_source).strip()
        if text.isdigit():
            return int(text), "camera"
        lower = text.lower()
        if lower.startswith(("rtsp://", "rtmp://", "http://", "https://")):
            return text, "stream"
        return text, "video"

    def open(self) -> None:
        """Open the OpenCV capture device or video file."""
        parsed, source_type = self.parse_source(self.source)
        self.is_live = source_type in ("camera", "stream")
        self.cap = cv2.VideoCapture(parsed)
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source}")

        reported_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = reported_fps if 1.0 <= reported_fps <= 120.0 else 25.0
        self.total_frames = (
            0 if self.is_live else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        )
        max_buf = max(30, int(self.fps * self.buffer_seconds * 2))
        self._frame_buffer = deque(maxlen=max_buf)
        self._start_wall_time = time.monotonic()

    def close(self) -> None:
        """Release the underlying OpenCV VideoCapture."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoProcessor":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize and optionally apply CLAHE contrast normalization."""
        h, w = frame.shape[:2]
        if w != self.target_width or h != self.target_height:
            interp = cv2.INTER_AREA if w > self.target_width else cv2.INTER_LINEAR
            resized = cv2.resize(
                frame, (self.target_width, self.target_height), interpolation=interp
            )
        else:
            resized = frame.copy()

        if not self.enhance_contrast:
            return resized

        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def push_to_buffer(self, frame_idx: int, frame: np.ndarray, timestamp_sec: float) -> None:
        """Store a copy of an annotated or raw frame in the rolling buffer."""
        self._frame_buffer.append((frame_idx, frame.copy(), timestamp_sec))

    def get_buffered_frames(
        self, start_sec: float, end_sec: float | None = None
    ) -> list[np.ndarray]:
        """Return buffered frames falling within [start_sec, end_sec]."""
        frames: list[np.ndarray] = []
        for _, frame, ts in self._frame_buffer:
            if ts >= start_sec and (end_sec is None or ts <= end_sec):
                frames.append(frame)
        return frames

    def iter_frames(self, max_frames: int | None = None) -> Iterator[FramePacket]:
        """Yield preprocessed FramePackets from the video source."""
        if self.cap is None:
            self.open()
        assert self.cap is not None

        raw_idx = 0
        yielded = 0
        while True:
            ok, raw_frame = self.cap.read()
            if not ok or raw_frame is None:
                break

            if raw_idx % self.frame_skip != 0:
                raw_idx += 1
                continue

            processed = self.preprocess_frame(raw_frame)
            if self.is_live:
                video_ts = time.monotonic() - self._start_wall_time
            else:
                pos_msec = float(self.cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                video_ts = pos_msec / 1000.0 if pos_msec > 0 else (raw_idx / self.fps)

            packet = FramePacket(
                frame_idx=raw_idx,
                raw_frame=raw_frame,
                processed_frame=processed,
                timestamp=datetime.now(timezone.utc),
                video_timestamp_sec=video_ts,
                fps=self.fps / self.frame_skip,
            )
            yield packet

            raw_idx += 1
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break


def verify_video_readable(path: Path) -> dict[str, float | int]:
    """Quickly inspect video metadata without decoding every frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return {
            "fps": fps,
            "frame_count": frames,
            "width": width,
            "height": height,
            "duration_sec": (frames / fps) if fps > 0 else 0.0,
        }
    finally:
        cap.release()


def open_browser_video_writer(
    output_path: Path, fps: float, frame_size: tuple[int, int]
) -> cv2.VideoWriter:
    """Create an MP4 VideoWriter preferring browser-playable H.264 codecs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if 5.0 <= fps <= 60.0 else 20.0
    attempts: list[tuple[int, str]] = []
    if sys.platform.startswith("win"):
        attempts.extend([(cv2.CAP_MSMF, "avc1"), (cv2.CAP_MSMF, "H264")])
    attempts.extend([(cv2.CAP_ANY, "avc1"), (cv2.CAP_ANY, "mp4v"), (cv2.CAP_ANY, "XVID")])

    for api, codec in attempts:
        writer = cv2.VideoWriter(
            str(output_path), api, cv2.VideoWriter_fourcc(*codec), safe_fps, frame_size
        )
        if writer.isOpened():
            return writer
        writer.release()
    return cv2.VideoWriter()
