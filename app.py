"""VisionGuard Streamlit Dashboard Application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from visionguard.pipeline import create_storage_manager
from visionguard.ui.live_monitoring import render_live_monitoring
from visionguard.ui.styles import get_default_pipeline_options, inject_custom_css
from visionguard.ui.video_analysis import render_video_analysis
from visionguard.ui.violation_history import render_violation_history

st.set_page_config(
    page_title="VisionGuard | Traffic Violation & ANPR",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main() -> None:
    inject_custom_css()
    settings = get_settings()
    storage = create_storage_manager(settings)
    road_cfg, runtime_opts = get_default_pipeline_options(settings)

    model_badge = (
        '<span class="vg-badge vg-badge-ok">YOLOv8n Fine-Tuned</span>'
        if settings.has_custom_model
        else '<span class="vg-badge vg-badge-warn">YOLOv8n Base</span>'
    )
    anpr_badge = (
        '<span class="vg-badge vg-badge-info">ANPR Active</span>'
        if settings.plate_model_path.exists()
        else '<span class="vg-badge vg-badge-info">ANPR OCR</span>'
    )
    db_badge = (
        '<span class="vg-badge vg-badge-ok">Supabase Connected</span>'
        if storage.is_supabase_enabled
        else '<span class="vg-badge vg-badge-warn">Local Storage</span>'
    )

    st.markdown(
        f"""
        <div class="vg-header">
            <div class="vg-header-row">
                <div>
                    <h1>VisionGuard</h1>
                    <p>Traffic Violation Detection, ANPR &amp; Evidence Platform</p>
                </div>
                <div class="vg-badges">{model_badge}{anpr_badge}{db_badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "Live Monitoring",
            "Video Analysis",
            "Violation History",
        ]
    )

    with tabs[0]:
        render_live_monitoring(settings, storage, road_cfg, runtime_opts)
    with tabs[1]:
        render_video_analysis(settings, storage, road_cfg, runtime_opts)
    with tabs[2]:
        render_violation_history(storage)


if __name__ == "__main__":
    main()
