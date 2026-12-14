"""Recorded traffic video upload and batch analysis tab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import streamlit as st

from config.settings import Settings
from visionguard.anpr import ANPRProcessor
from visionguard.lane_analyzer import infer_video_flow_direction
from visionguard.models import LaneZone, RoadGeometryConfig
from visionguard.pipeline import VisionGuardPipeline
from visionguard.storage import StorageManager
from visionguard.video_processor import verify_video_readable

def _build_upload_road_config(
    video_path: Path, settings: Settings
) -> RoadGeometryConfig:
    """Create a clean full-frame road config with no lane or shoulder overlays."""
    try:
        from ultralytics import YOLO

        model = YOLO(str(settings.active_vehicle_model))
    except Exception:
        model = None
    direction = infer_video_flow_direction(video_path, model=model)

    return RoadGeometryConfig(
        name="Uploaded Video Analysis",
        lanes=[
            LaneZone(
                lane_id="monitored_road",
                label="Monitored Road",
                polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                expected_direction=direction,
                is_emergency=False,
            )
        ],
        solid_lines=[],
        auto_detect_lanes=False,
        show_overlay=False,
    )


def render_video_analysis(
    settings: Settings,
    storage: StorageManager,
    road_cfg: RoadGeometryConfig,
    runtime_opts: dict[str, Any],
) -> None:
    """Render uploaded video analysis workflow matching Live Monitoring's feed dimensions."""
    del road_cfg  # Uploaded videos use clean overlay-free flow config instead of highway preset

    uploaded = st.file_uploader(
        "Upload Traffic Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="vg_uploaded_video",
    )

    col_run, _ = st.columns([1.2, 3.8])
    with col_run:
        run_clicked = st.button("Run Video Analysis", type="primary", width="stretch")

    if uploaded is None:
        st.info("Upload video to begin analysis.")
        return

    upload_dir = settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    target_video = upload_dir / uploaded.name
    file_sig = f"{getattr(uploaded, 'file_id', uploaded.name)}:{uploaded.size}"
    if st.session_state.get("vg_va_written_file_sig") != file_sig or not target_video.exists():
        target_video.write_bytes(uploaded.getbuffer())
        st.session_state["vg_va_written_file_sig"] = file_sig

    try:
        verify_video_readable(target_video)
    except Exception as exc:
        st.error(f"Could not read video: {exc}")
        return

    cached_result = st.session_state.get("vg_va_last_result")
    has_cached_for_target = (
        isinstance(cached_result, dict)
        and cached_result.get("video_path") == str(target_video)
    )
    if not run_clicked and not has_cached_for_target:
        return

    # Match Live Monitoring's [3.0, 1.8] column proportions for identical video width & height
    col_feed, _ = st.columns([3.0, 1.8])
    with col_feed:
        progress_slot = st.empty()
        video_slot = st.empty()
        m1, m2, m3, m4 = st.columns(4)
        kpi_frames = m1.empty()
        kpi_vehicles = m2.empty()
        kpi_violations = m3.empty()
        kpi_fps = m4.empty()

    if run_clicked:
        output_video = settings.data_dir / "outputs" / f"annotated_{target_video.stem}.mp4"
        progress_bar = progress_slot.progress(0.0, text="Analyzing video...")
        analysis_road_cfg = _build_upload_road_config(target_video, settings)

        pipeline = VisionGuardPipeline(
            settings=settings,
            road_config=analysis_road_cfg,
            storage_manager=storage,
            anpr_processor=ANPRProcessor(
                plate_model_path=settings.plate_model_path,
                enabled=bool(runtime_opts["anpr_enabled"]),
            ),
            confidence=float(runtime_opts["confidence"]),
            anpr_interval_frames=3,
        )
        pipeline.violation_detector.emergency_dwell_seconds = float(
            runtime_opts["emergency_dwell"]
        )

        def _on_progress(done: int, total: int, result) -> None:
            frac = min(1.0, done / max(1, total))
            progress_bar.progress(
                frac,
                text=f"Frame {done}/{total} · Active: {len(result.tracked_vehicles)} · {result.processing_fps:.1f} FPS",
            )
            if done % 3 == 0 or result.new_violations:
                rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
                video_slot.image(rgb, channels="RGB", width="stretch")
                kpi_frames.metric("Frames Processed", done)
                kpi_vehicles.metric("Unique Vehicles", result.total_unique_vehicles)
                kpi_violations.metric("Violations Detected", sum(pipeline._session_violation_counts.values()))
                kpi_fps.metric("Processing FPS", f"{result.processing_fps:.1f}")

        summary = pipeline.process_video_file(
            video_path=target_video,
            output_video_path=output_video,
            source_name=target_video.name,
            frame_skip=3,
            progress_callback=_on_progress,
        )
        progress_slot.empty()

        session = summary["session"]
        st.session_state["vg_va_last_result"] = {
            "video_path": str(target_video),
            "output_video": str(output_video),
            "session": session,
        }
    else:
        output_video = Path(cached_result["output_video"])
        session = cached_result["session"]

    if output_video.exists():
        video_slot.video(str(output_video))

    kpi_frames.metric("Frames Processed", session["frames_processed"])
    kpi_vehicles.metric("Unique Vehicles", session["total_vehicles"])
    kpi_violations.metric("Violations Detected", session["total_violations"])
    kpi_fps.metric("Average FPS", session["avg_fps"])
