"""Shared UI styling, badges, and default pipeline options for VisionGuard."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from config.settings import Settings
from visionguard.lane_analyzer import road_config_from_dict
from visionguard.models import RoadGeometryConfig


def inject_custom_css() -> None:
    """Apply crisp white corporate theme, typography, cards, and clean tab bar."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Roboto+Slab:wght@400;500;600;700&family=JetBrains+Mono:wght@600;700&display=swap');

        html, body, .stApp, .stApp * {
            font-family: 'Roboto Slab', Georgia, serif;
        }
        html, body, .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        [data-testid="stDecoration"],
        #MainMenu {
            display: none !important;
            visibility: hidden !important;
        }
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        .vg-header {
            padding: 1.25rem 1.6rem;
            border-radius: 14px;
            background: #FFFFFF;
            border: 1.5px solid #CBD5E1;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
            margin-top: 0.25rem;
            margin-bottom: 1.25rem;
        }
        .vg-header-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .vg-header h1 {
            margin: 0;
            font-family: 'Cormorant Garamond', Georgia, serif !important;
            font-size: 2.05rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            color: #0F172A;
            line-height: 1.15;
        }
        .vg-header p {
            margin: 0.22rem 0 0 0;
            color: #475569;
            font-size: 0.9rem;
            font-weight: 400;
        }
        .vg-badges {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .vg-badge {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .vg-badge-ok {
            background: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
        }
        .vg-badge-info {
            background: #EFF6FF;
            color: #1E40AF;
            border: 1px solid #BFDBFE;
        }
        .vg-badge-warn {
            background: #FFFBEB;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .vg-section-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #1E293B;
            margin: 0.35rem 0 0.65rem 0;
        }
        .vg-plate-pill {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.84rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
            background: #FEF9C3;
            color: #0F172A;
            border: 1.5px solid #0F172A;
        }
        .vg-plate-unknown {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.80rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
            background: #F1F5F9;
            color: #64748B;
            border: 1px solid #CBD5E1;
        }
        .vg-alert-card {
            padding: 0.75rem 0.95rem;
            border-radius: 10px;
            background: #FEF2F2;
            border: 1px solid #FECACA;
            margin-bottom: 0.55rem;
        }
        .vg-alert-title {
            font-size: 0.86rem;
            font-weight: 700;
            color: #991B1B;
            margin-bottom: 0.25rem;
        }
        .vg-alert-meta {
            font-size: 0.80rem;
            color: #475569;
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: #64748B !important;
            font-weight: 600 !important;
            font-size: 0.80rem !important;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 700 !important;
        }
        [data-baseweb="tab-list"] {
            background: #F8FAFC;
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            gap: 0.35rem;
            margin-bottom: 0.75rem;
        }
        [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.45rem 1.1rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: #475569;
            background: transparent;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background: #2563EB !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.22);
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.15s ease;
        }
        [data-testid="stImage"] img {
            border-radius: 12px;
            border: 1px solid #E2E8F0;
        }
        hr {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_plate_badge(plate_number: str) -> str:
    """Return a styled HTML license-plate badge."""
    safe = html.escape(str(plate_number or "UNKNOWN"))
    if safe == "UNKNOWN":
        return '<span class="vg-plate-unknown">UNKNOWN</span>'
    return f'<span class="vg-plate-pill">{safe}</span>'


def get_default_pipeline_options(settings: Settings) -> tuple[RoadGeometryConfig, dict[str, Any]]:
    """Return default road geometry and runtime pipeline options."""
    presets = settings.load_lane_presets()
    default_preset = presets.get("default_highway") or next(iter(presets.values()), {})
    road_cfg = road_config_from_dict(default_preset, auto_detect_lanes=False)
    runtime_opts = {
        "confidence": float(settings.detection_confidence),
        "frame_skip": 1,
        "anpr_enabled": bool(settings.anpr_enabled),
        "emergency_dwell": float(settings.emergency_dwell_seconds),
    }
    return road_cfg, runtime_opts
