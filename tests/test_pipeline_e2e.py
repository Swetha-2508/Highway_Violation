"""End-to-end integration test running VisionGuardPipeline on a generated highway video."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from config.settings import get_settings
from visionguard.anpr import ANPRProcessor
from visionguard.demo_generator import default_demo_vehicles, generate_demo_highway_video
from visionguard.lane_analyzer import road_config_from_dict
from visionguard.models import VehicleDetection
from visionguard.pipeline import VisionGuardPipeline
from visionguard.storage import LocalRepository, StorageManager


class _SyntheticGroundTruthBackend:
    """Deterministic detector+tracker backend matching the synthetic demo video frames."""

    def __init__(self, ground_truth: list[dict[str, object]]) -> None:
        self._gt = {int(item["frame_idx"]): item["detections"] for item in ground_truth}
        self._cursor = 0

    def reset_tracker(self) -> None:
        self._cursor = 0

    def track_frame(self, _frame) -> list[VehicleDetection]:
        dets = self._gt.get(self._cursor, [])
        self._cursor += 1
        return [
            VehicleDetection(
                bbox=tuple(d["bbox"]),  # type: ignore[arg-type]
                confidence=0.95,
                class_id=0,
                class_name=str(d["class_name"]),
                track_id=int(d["track_id"]),
            )
            for d in dets  # type: ignore[attr-defined]
        ]


class TestPipelineE2E(unittest.TestCase):
    def test_end_to_end_pipeline_on_demo_highway_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            settings = get_settings()
            settings.data_dir = tmp_path / "data"
            settings.evidence_dir = tmp_path / "evidence"
            settings.ensure_directories()

            demo_video = tmp_path / "demo_highway.mp4"
            _, ground_truth = generate_demo_highway_video(
                demo_video, duration_sec=6.0, fps=20, width=1280, height=720
            )
            self.assertTrue(demo_video.exists())

            presets = settings.load_lane_presets()
            road_cfg = road_config_from_dict(
                presets["default_highway"], auto_detect_lanes=True
            )
            storage = StorageManager(local_repo=LocalRepository(settings.sqlite_db_path))
            anpr = ANPRProcessor(enabled=False)

            pipeline = VisionGuardPipeline(
                settings=settings,
                road_config=road_cfg,
                detector_backend=_SyntheticGroundTruthBackend(ground_truth),
                storage_manager=storage,
                anpr_processor=anpr,
            )

            output_video = tmp_path / "annotated_demo.mp4"
            summary = pipeline.process_video_file(
                video_path=demo_video,
                output_video_path=output_video,
                source_name="e2e_demo",
            )

            self.assertTrue(
                output_video.exists() and output_video.stat().st_size > 0
            )
            self.assertEqual(
                summary["session"]["total_vehicles"], len(default_demo_vehicles())
            )

            violation_types = {v["violation_type"] for v in summary["violations"]}
            self.assertIn("wrong_way_driving", violation_types)
            self.assertIn("solid_line_crossing", violation_types)
            self.assertIn("emergency_lane_misuse", violation_types)

            stored = storage.list_violations()
            self.assertGreaterEqual(len(stored), 3)
            for record in stored:
                self.assertTrue(record["image_path"] and Path(record["image_path"]).exists())
                self.assertTrue(record["clip_path"] and Path(record["clip_path"]).exists())


if __name__ == "__main__":
    unittest.main()
