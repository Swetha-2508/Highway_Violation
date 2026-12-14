"""Violation history browser, CSV export, and evidence media inspector."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from visionguard.storage import StorageManager
from visionguard.ui.styles import format_plate_badge


def render_violation_history(storage: StorageManager) -> None:
    """Render violation log, CSV export, and evidence viewer."""
    records = storage.list_violations(limit=250)

    if not records:
        st.info("No violation records found.")
        return

    df = pd.DataFrame(records)
    cols = [
        c
        for c in (
            "violation_id",
            "detected_at",
            "violation_type",
            "vehicle_type",
            "plate_number",
            "source_name",
            "review_status",
        )
        if c in df.columns
    ]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_bytes = df[cols].to_csv(index=False).encode("utf-8")

    exp1, _ = st.columns([1.2, 4.2])
    with exp1:
        st.download_button(
            "Export Table (.csv)",
            data=csv_bytes,
            file_name=f"visionguard_violations_{stamp}.csv",
            mime="text/csv",
            width="stretch",
        )

    id_options = [r["violation_id"] for r in records]
    table_event = st.dataframe(
        df[cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="vh_table",
    )
    selected_rows = list(getattr(getattr(table_event, "selection", None), "rows", []) or [])
    sel_row = selected_rows[0] if selected_rows else None
    if (
        sel_row is not None
        and 0 <= sel_row < len(id_options)
        and sel_row != st.session_state.get("vh_last_table_row")
    ):
        st.session_state["vh_selected_id"] = id_options[sel_row]
        st.session_state["vh_last_table_row"] = sel_row
    elif sel_row is None and st.session_state.get("vh_last_table_row") is not None:
        st.session_state["vh_last_table_row"] = None

    if st.session_state.get("vh_selected_id") not in id_options:
        st.session_state["vh_selected_id"] = id_options[0]

    selected_id = st.selectbox("Inspect Violation", options=id_options, key="vh_selected_id")
    selected = next((r for r in records if r["violation_id"] == selected_id), None)
    if selected is None:
        return

    c_img, c_meta = st.columns([3, 2])
    with c_img:
        img_path = selected.get("image_path")
        img_url = selected.get("image_url")
        if img_path and Path(img_path).exists():
            st.image(img_path, caption=f"Snapshot · {selected_id}", width="stretch")
        elif img_url:
            st.image(img_url, caption=f"Snapshot · {selected_id}", width="stretch")

        clip_path = selected.get("clip_path")
        clip_url = selected.get("clip_url")
        if clip_path and Path(clip_path).exists():
            st.video(clip_path)
        elif clip_url:
            st.video(clip_url)

    with c_meta:
        st.markdown(
            f"**Detected Plate:** {format_plate_badge(selected.get('plate_number', 'UNKNOWN'))}",
            unsafe_allow_html=True,
        )
        summary_df = pd.DataFrame(
            [
                ("Violation ID", selected.get("violation_id")),
                ("Violation Type", str(selected.get("violation_type", "")).replace("_", " ").title()),
                ("Vehicle Type", str(selected.get("vehicle_type") or "N/A").title()),
                ("Source", selected.get("source_name") or "N/A"),
                ("Detected At", selected.get("detected_at")),
                ("Video Timestamp", f"{float(selected.get('video_timestamp_sec') or 0.0):.2f}s"),
                ("Review Status", str(selected.get("review_status", "unverified")).replace("_", " ").title()),
            ],
            columns=["Field", "Value"],
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        p_path = selected.get("plate_image_path")
        p_url = selected.get("plate_image_url")
        if p_path and Path(p_path).exists():
            st.image(p_path, caption="License Plate Crop")
        elif p_url:
            st.image(p_url, caption="License Plate Crop")

        review_status = str(selected.get("review_status") or "unverified").strip().lower()
        if review_status != "confirmed":
            b1, b2 = st.columns(2)
            if b1.button("Confirm", width="stretch"):
                storage.update_review_status(selected_id, "confirmed")
                st.rerun()
            if b2.button("Delete", type="secondary", width="stretch"):
                storage.delete_violation(selected_id)
                st.session_state.pop("vh_selected_id", None)
                st.session_state.pop("vh_last_table_row", None)
                st.session_state.pop("vh_table", None)
                st.rerun()
