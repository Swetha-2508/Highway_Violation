"""Live monitoring tab: webcam, CCTV/IP RTSP stream, or real-world ANPR demo feed."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st

from config.settings import Settings
from visionguard.anpr import ANPRProcessor
from visionguard.lane_analyzer import road_config_from_dict
from visionguard.models import LaneZone, RoadGeometryConfig
from visionguard.pipeline import VisionGuardPipeline
from visionguard.storage import StorageManager
from visionguard.ui.styles import format_plate_badge
from visionguard.video_processor import VideoProcessor


def _build_adaptive_rtsp_config() -> RoadGeometryConfig:
    """Overlay-free initial config for external RTSP/HTTP streams (calibrated from live motion)."""
    return RoadGeometryConfig(
        name="Live RTSP Stream",
        lanes=[],
        solid_lines=[],
        auto_detect_lanes=False,
        show_overlay=False,
    )


def _calibrate_rtsp_flow(
    pipeline: VisionGuardPipeline,
    tracked_vehicles: list[Any],
    frame_width: int,
    votes: dict[str, list[tuple[float, float]]],
    seen_ids: set[int],
) -> None:
    """Learn normal traffic flow direction per carriageway half from live moving vehicles."""
    split_x = frame_width * 0.48
    updated = False
    for tv in tracked_vehicles:
        if tv.track_id in seen_ids or len(tv.trajectory) < 5:
            continue
        p0 = tv.trajectory[-5]
        p1 = tv.trajectory[-1]
        dx = p1.bottom_x - p0.bottom_x
        dy = p1.bottom_y - p0.bottom_y
        dist = math.hypot(dx, dy)
        if dist < 18.0:
            continue
        side = "left" if p1.bottom_x < split_x else "right"
        votes.setdefault(side, []).append((dx / dist, dy / dist))
        seen_ids.add(tv.track_id)
        updated = True

    if not updated:
        return

    zones: list[LaneZone] = []
    bounds = {
        "left": [(0.0, 0.0), (0.48, 0.0), (0.48, 1.0), (0.0, 1.0)],
        "right": [(0.48, 0.0), (1.0, 0.0), (1.0, 1.0), (0.48, 1.0)],
    }
    for side, poly in bounds.items():
        vecs = votes.get(side, [])
        if len(vecs) >= 2:
            sx = sum(v[0] for v in vecs)
            sy = sum(v[1] for v in vecs)
            mag = math.hypot(sx, sy)
            if mag > 1e-3:
                zones.append(
                    LaneZone(
                        lane_id=f"{side}_carriageway",
                        label=f"{side.title()} Flow",
                        polygon=poly,
                        expected_direction=(sx / mag, sy / mag),
                        is_emergency=False,
                    )
                )
    if zones:
        pipeline.lane_analyzer.road_config.lanes = zones


def render_live_monitoring(
    settings: Settings,
    storage: StorageManager,
    road_cfg: RoadGeometryConfig,
    runtime_opts: dict[str, Any],
) -> None:
    """Render live monitoring with real-time ANPR vehicle table and violation cards."""
    source_mode = st.radio(
        "Input Source",
        options=["Simulated Live Feed (Demo)", "IP / CCTV Stream (RTSP/HTTP)"],
        horizontal=True,
        key="vg_live_source_mode",
    )

    prev_source_mode = st.session_state.get("vg_last_live_source_mode")
    if prev_source_mode is not None and prev_source_mode != source_mode:
        st.session_state.vg_live_running = False
    st.session_state["vg_last_live_source_mode"] = source_mode

    stream_url_slot = st.empty()
    source_name = "live_camera"
    source_value: str | int = ""
    if source_mode == "IP / CCTV Stream (RTSP/HTTP)":
        rtsp_url = stream_url_slot.text_input(
            "Stream URL",
            placeholder="rtsp://username:password@192.168.1.50:554/stream1",
            key="vg_rtsp_url",
        )
        source_value = rtsp_url.strip()
        source_name = "ip_camera"
        road_cfg = _build_adaptive_rtsp_config()
    else:
        stream_url_slot.empty()
        presets = settings.load_lane_presets()
        source_value = str(settings.data_dir / "samples" / "highway_anpr_demo.mp4")
        if "samay_2_highway" in presets:
            road_cfg = road_config_from_dict(presets["samay_2_highway"], auto_detect_lanes=False)
        source_name = "highway_cctv_demo"

    if "vg_live_running" not in st.session_state:
        st.session_state.vg_live_running = False

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Start Monitoring", type="primary", width="stretch"):
            st.session_state.vg_live_running = True
    with b2:
        if st.button("Stop Monitoring", width="stretch"):
            st.session_state.vg_live_running = False

    col_feed, col_side = st.columns([3.0, 1.8])
    with col_feed:
        frame_placeholder = st.empty()
        m1, m2, m3, m4 = st.columns(4)
        kpi_fps = m1.empty()
        kpi_active = m2.empty()
        kpi_unique = m3.empty()
        kpi_violations = m4.empty()
    with col_side:
        st.markdown('<div class="vg-section-title">Detected Vehicles &amp; ANPR</div>', unsafe_allow_html=True)
        vehicles_table_slot = st.empty()
        st.markdown('<div class="vg-section-title">Violation Alerts</div>', unsafe_allow_html=True)
        alerts_slot = st.empty()

    if not st.session_state.vg_live_running:
        frame_placeholder.info("Select an input source and click Start Monitoring.")
        vehicles_table_slot.caption("No vehicles detected yet.")
        alerts_slot.caption("No active alerts.")
        return

    if source_mode == "IP / CCTV Stream (RTSP/HTTP)" and not source_value:
        st.error("Enter a valid RTSP or HTTP stream URL.")
        st.session_state.vg_live_running = False
        return

    if source_mode == "Simulated Live Feed (Demo)" and not Path(str(source_value)).exists():
        st.error("Demo video file not found at data/samples/highway_anpr_demo.mp4.")
        st.session_state.vg_live_running = False
        return

    try:
        pipeline = VisionGuardPipeline(
            settings=settings,
            road_config=road_cfg,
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
    except Exception as exc:
        st.error(f"Pipeline initialization error: {exc}")
        st.session_state.vg_live_running = False
        return

    recent_alerts: list[dict[str, Any]] = []
    limit = 300 if source_mode == "Simulated Live Feed (Demo)" else None

    try:
        with VideoProcessor(
            source=source_value,
            target_width=settings.target_width,
            target_height=settings.target_height,
            frame_skip=int(runtime_opts["frame_skip"]),
            buffer_seconds=settings.pre_violation_seconds + settings.post_violation_seconds + 1.0,
        ) as vp:
            processed = 0
            last_ts = 0.0
            rtsp_votes: dict[str, list[tuple[float, float]]] = {}
            rtsp_voted_ids: set[int] = set()
            is_rtsp_mode = source_mode == "IP / CCTV Stream (RTSP/HTTP)"
            for packet in vp.iter_frames(max_frames=limit):
                if not st.session_state.vg_live_running:
                    break
                result = pipeline.process_packet(
                    packet,
                    video_processor=vp,
                    source_name=source_name,
                    source_type="camera" if is_rtsp_mode else "stream",
                )
                if is_rtsp_mode and processed < 40:
                    _calibrate_rtsp_flow(
                        pipeline,
                        result.tracked_vehicles,
                        settings.target_width,
                        rtsp_votes,
                        rtsp_voted_ids,
                    )
                processed += 1
                last_ts = packet.video_timestamp_sec

                rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb, channels="RGB", width="stretch")

                kpi_fps.metric("Processing FPS", f"{result.processing_fps:.1f}")
                kpi_active.metric("Active Vehicles", len(result.tracked_vehicles))
                kpi_unique.metric("Unique Tracked", result.total_unique_vehicles)
                kpi_violations.metric("Violations", sum(pipeline._session_violation_counts.values()))

                if result.tracked_vehicles:
                    veh_rows = [
                        {
                            "ID": tv.track_id,
                            "Class": tv.class_name.title(),
                            "Lane": tv.current_lane_id or "—",
                            "Plate": tv.best_plate_number,
                            "OCR": f"{tv.best_plate_confidence:.0%}" if tv.best_plate_confidence > 0 else "—",
                        }
                        for tv in result.tracked_vehicles
                    ]
                    vehicles_table_slot.dataframe(
                        pd.DataFrame(veh_rows), width="stretch", hide_index=True
                    )

                for ev in result.new_violations:
                    recent_alerts.insert(0, ev.to_dict())

                if recent_alerts:
                    cards_html = "".join(
                        f"""
                        <div class="vg-alert-card">
                            <div class="vg-alert-title">{a['violation_type'].replace('_', ' ').title()}</div>
                            <div class="vg-alert-meta">
                                <span>#{a['vehicle_id']} {str(a['vehicle_type']).title()}</span>
                                {format_plate_badge(a['plate_number'])}
                                <span>Lane: {a.get('lane_id') or 'N/A'}</span>
                            </div>
                        </div>
                        """
                        for a in recent_alerts[:5]
                    )
                    alerts_slot.markdown(cards_html, unsafe_allow_html=True)

                if source_mode == "Simulated Live Feed (Demo)":
                    time.sleep(0.01)

            pipeline.evidence.update_pending_clips(vp, last_ts, force=True)

        storage.save_traffic_session(
            {
                "session_id": f"LIVE-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
                "source_name": source_name,
                "source_type": "live",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "ended_at": datetime.now(timezone.utc).isoformat(),
                "frames_processed": processed,
                "total_vehicles": pipeline.tracker_manager.total_unique_vehicles,
                "total_violations": len(recent_alerts),
                "vehicle_counts": pipeline.tracker_manager.get_vehicle_counts_by_class(),
                "violation_counts": dict(pipeline._session_violation_counts),
                "lane_counts": {k: len(v) for k, v in pipeline._session_lane_counts.items()},
                "avg_fps": 0.0,
                "metadata": {},
            }
        )
        st.session_state.vg_live_running = False
        st.success(f"Completed: {processed} frames processed, {len(recent_alerts)} violations logged.")
    except Exception as exc:
        st.session_state.vg_live_running = False
        st.error(f"Stream error: {exc}")
