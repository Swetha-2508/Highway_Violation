"""Traffic analytics dashboard tab using Altair + Pandas."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from visionguard.storage import StorageManager


def _style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0", domainColor="#CBD5E1", labelColor="#475569", titleColor="#334155")
        .configure_legend(labelColor="#334155", titleColor="#0F172A")
    )


def render_traffic_analytics(storage: StorageManager) -> None:
    """Render aggregated traffic volume, violation distributions, and temporal trends."""
    violations = storage.list_violations(limit=1000)
    sessions = storage.list_traffic_sessions(limit=200)

    if not violations and not sessions:
        st.info("No monitoring sessions or violations recorded yet.")
        return

    df_v = pd.DataFrame(violations) if violations else pd.DataFrame()
    df_s = pd.DataFrame(sessions) if sessions else pd.DataFrame()

    total_violations = len(df_v)
    total_vehicles = int(df_s["total_vehicles"].sum()) if not df_s.empty else 0
    total_sessions = len(df_s)
    anpr_rate = 0.0
    if not df_v.empty and "plate_number" in df_v.columns:
        recognized = (df_v["plate_number"].fillna("UNKNOWN") != "UNKNOWN").sum()
        anpr_rate = (recognized / len(df_v)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Monitoring Sessions", total_sessions)
    k2.metric("Vehicles Tracked", total_vehicles)
    k3.metric("Total Violations", total_violations)
    k4.metric("ANPR Recognition", f"{anpr_rate:.1f}%")

    if not df_v.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="vg-section-title">Violations by Type</div>', unsafe_allow_html=True)
            type_counts = (
                df_v["violation_type"]
                .value_counts()
                .rename_axis("violation_type")
                .reset_index(name="count")
            )
            chart_type = _style_chart(
                alt.Chart(type_counts)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("count:Q", title="Count"),
                    y=alt.Y("violation_type:N", sort="-x", title="Type"),
                    color=alt.Color("violation_type:N", legend=None),
                    tooltip=["violation_type", "count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_type, width="stretch")

        with c2:
            st.markdown('<div class="vg-section-title">Violations by Vehicle Class</div>', unsafe_allow_html=True)
            veh_counts = (
                df_v["vehicle_type"]
                .value_counts()
                .rename_axis("vehicle_type")
                .reset_index(name="count")
            )
            chart_veh = _style_chart(
                alt.Chart(veh_counts)
                .mark_arc(innerRadius=55)
                .encode(
                    theta=alt.Theta("count:Q"),
                    color=alt.Color("vehicle_type:N", title="Class"),
                    tooltip=["vehicle_type", "count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_veh, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            st.markdown('<div class="vg-section-title">Violation Timeline</div>', unsafe_allow_html=True)
            df_time = df_v.copy()
            df_time["detected_dt"] = pd.to_datetime(
                df_time["detected_at"], errors="coerce", utc=True
            )
            df_time = df_time.dropna(subset=["detected_dt"])
            if not df_time.empty:
                df_time["bucket"] = df_time["detected_dt"].dt.floor("min")
                trend = (
                    df_time.groupby(["bucket", "violation_type"])
                    .size()
                    .reset_index(name="count")
                )
                chart_trend = _style_chart(
                    alt.Chart(trend)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("bucket:T", title="Time (UTC)"),
                        y=alt.Y("count:Q", title="Violations"),
                        color=alt.Color("violation_type:N", title="Type"),
                        tooltip=["bucket:T", "violation_type", "count"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(chart_trend, width="stretch")

        with c4:
            st.markdown('<div class="vg-section-title">Lane Hotspots</div>', unsafe_allow_html=True)
            df_lane = df_v.copy()
            df_lane["lane_id"] = df_lane["lane_id"].fillna("unassigned")
            lane_counts = (
                df_lane["lane_id"]
                .value_counts()
                .rename_axis("lane_id")
                .reset_index(name="count")
            )
            chart_lane = _style_chart(
                alt.Chart(lane_counts)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("lane_id:N", title="Lane"),
                    y=alt.Y("count:Q", title="Violations"),
                    color=alt.Color("lane_id:N", legend=None),
                    tooltip=["lane_id", "count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_lane, width="stretch")

    if not df_s.empty:
        rows = []
        for _, row in df_s.iterrows():
            vc = row.get("vehicle_counts") or {}
            if isinstance(vc, dict):
                for cls_name, cnt in vc.items():
                    rows.append({"vehicle_class": cls_name, "count": int(cnt)})
        if rows:
            st.markdown('<div class="vg-section-title">Vehicle Mix Across Sessions</div>', unsafe_allow_html=True)
            df_mix = (
                pd.DataFrame(rows)
                .groupby("vehicle_class", as_index=False)["count"]
                .sum()
            )
            chart_mix = _style_chart(
                alt.Chart(df_mix)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("vehicle_class:N", title="Vehicle Class"),
                    y=alt.Y("count:Q", title="Unique Vehicles"),
                    color=alt.Color("vehicle_class:N", legend=None),
                    tooltip=["vehicle_class", "count"],
                )
                .properties(height=220)
            )
            st.altair_chart(chart_mix, width="stretch")

        with st.expander("Recent Sessions"):
            display_cols = [
                c
                for c in (
                    "session_id",
                    "source_name",
                    "source_type",
                    "frames_processed",
                    "total_vehicles",
                    "total_violations",
                    "avg_fps",
                    "started_at",
                )
                if c in df_s.columns
            ]
            st.dataframe(df_s[display_cols], width="stretch", hide_index=True)
