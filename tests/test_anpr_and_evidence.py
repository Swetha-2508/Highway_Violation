"""Unit tests for ANPR preprocessing/voting and automatic evidence generation."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from visionguard.anpr import ANPRProcessor, clean_plate_text, preprocess_plate_crop
from visionguard.evidence import EvidenceGenerator
from visionguard.models import TrackedVehicle, ViolationCandidate, ViolationType
from visionguard.video_processor import VideoProcessor


class _MockEasyOCRReader:
    def __init__(self, responses: list[tuple[object, str, float]]) -> None:
        self._responses = responses

    def readtext(self, image, allowlist=None, detail=1):
        return self._responses


class TestANPRAndEvidence(unittest.TestCase):
    def test_clean_plate_text_and_preprocessing(self) -> None:
        self.assertEqual(clean_plate_text("mh-12 ab 1234!"), "MH12AB1234")
        self.assertEqual(clean_plate_text("AB"), "")
        crop = np.full((30, 100, 3), 200, dtype=np.uint8)
        processed = preprocess_plate_crop(crop)
        self.assertEqual(processed.ndim, 2)
        self.assertGreater(processed.shape[1], crop.shape[1])

    def test_anpr_multi_frame_voting(self) -> None:
        anpr = ANPRProcessor(enabled=True)
        anpr._reader = _MockEasyOCRReader([(None, "KA05CD5678", 0.91)])

        frame = np.full((300, 400, 3), 80, dtype=np.uint8)
        cv2.rectangle(frame, (150, 220), (250, 250), (245, 245, 245), -1)
        cv2.putText(
            frame, "KA05", (158, 244), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2
        )

        tv = TrackedVehicle(
            track_id=7,
            class_name="car",
            confidence=0.92,
            bbox=(100, 100, 300, 260),
            first_seen_sec=0.0,
            last_seen_sec=0.5,
        )
        plate, conf, _ = anpr.enrich_tracked_vehicle(frame, tv)
        self.assertEqual(plate, "KA05CD5678")
        self.assertGreaterEqual(conf, 0.9)

    def test_evidence_generation_snapshot_and_clip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            evidence_dir = tmp_path / "evidence"
            gen = EvidenceGenerator(
                evidence_dir=evidence_dir, pre_seconds=1.0, post_seconds=1.0
            )

            raw_video = tmp_path / "source.mp4"
            w, h = 640, 360
            writer = cv2.VideoWriter(
                str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h)
            )
            for i in range(15):
                img = np.full((h, w, 3), (30 + i * 5, 50, 70), dtype=np.uint8)
                writer.write(img)
            writer.release()

            with VideoProcessor(
                source=str(raw_video), target_width=w, target_height=h
            ) as vp:
                for pkt in vp.iter_frames():
                    vp.push_to_buffer(
                        pkt.frame_idx, pkt.processed_frame, pkt.video_timestamp_sec
                    )

                tv = TrackedVehicle(
                    track_id=5,
                    class_name="truck",
                    confidence=0.88,
                    bbox=(120, 100, 260, 240),
                    first_seen_sec=0.0,
                    last_seen_sec=0.8,
                    best_plate_number="MH12AB1234",
                    best_plate_confidence=0.87,
                    best_plate_crop=np.full((24, 90, 3), 240, dtype=np.uint8),
                )
                cand = ViolationCandidate(
                    track_id=5,
                    vehicle_type="truck",
                    violation_type=ViolationType.SOLID_LINE,
                    confidence=0.88,
                    lane_id="lane_1",
                    bbox=tv.bbox,
                    speed_px_per_sec=120.0,
                    timestamp=datetime.now(timezone.utc),
                    video_timestamp_sec=0.8,
                    frame_idx=8,
                    details={"crossed_line_id": "solid_center"},
                )
                sample_frame = np.zeros((h, w, 3), dtype=np.uint8)
                event = gen.create_evidence(
                    annotated_frame=sample_frame,
                    candidate=cand,
                    tracked_vehicle=tv,
                    video_processor=vp,
                    source_name="test_cam",
                    source_type="video",
                    fps=10.0,
                )
                gen.update_pending_clips(vp, current_video_ts=2.0, force=True)

            self.assertTrue(event.image_path and Path(event.image_path).exists())
            self.assertTrue(
                event.plate_image_path and Path(event.plate_image_path).exists()
            )
            self.assertTrue(event.clip_path and Path(event.clip_path).exists())
            self.assertGreater(Path(event.clip_path).stat().st_size, 0)

    def test_excel_evidence_export(self) -> None:
        import io
        from openpyxl import load_workbook
        from visionguard.excel_export import build_evidence_excel

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            snap = tmp_path / "snap.jpg"
            cv2.imwrite(str(snap), np.full((180, 320, 3), (40, 80, 120), dtype=np.uint8))

            records = [
                {
                    "violation_id": "VG-XLSX-001",
                    "detected_at": "2026-11-27T07:00:00+00:00",
                    "violation_type": "wrong_way_driving",
                    "vehicle_id": 12,
                    "vehicle_type": "car",
                    "plate_number": "MH12AB1234",
                    "plate_confidence": 0.94,
                    "lane_id": "lane_1",
                    "source_name": "highway_cam_1",
                    "video_timestamp_sec": 3.45,
                    "speed_px_per_sec": 145.2,
                    "review_status": "confirmed",
                    "image_path": str(snap),
                    "image_url": "https://example.com/snap.jpg",
                    "clip_url": "https://example.com/clip.mp4",
                    "metadata": {"cosine_similarity": -0.95},
                }
            ]
            xlsx_bytes = build_evidence_excel(records, include_thumbnails=True)
            wb = load_workbook(io.BytesIO(xlsx_bytes))
            self.assertEqual(wb.sheetnames, ["Violation Evidence", "Summary"])
            ws = wb["Violation Evidence"]
            self.assertEqual(ws["A2"].value, "VG-XLSX-001")
            self.assertEqual(ws["F2"].value, "MH12AB1234")
            self.assertEqual(len(ws._images), 1)


if __name__ == "__main__":
    unittest.main()
