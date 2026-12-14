"""System settings tab: YOLOv8n model status, Supabase sync, and lane presets."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config.settings import Settings
from visionguard.storage import StorageManager


def render_system_settings(settings: Settings, storage: StorageManager) -> None:
    """Render model status, Supabase diagnostics, and road geometry editor."""
    col_model, col_supa = st.columns(2)

    with col_model:
        st.markdown("#### Detection Model")
        if settings.has_custom_model:
            st.success("Fine-tuned YOLOv8n weights active")
            meta_file = settings.custom_model_path.with_suffix(".meta.json")
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                metrics = meta.get("metrics", {})
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("mAP@50", f"{metrics.get('map50', 0):.1%}")
                m2.metric("mAP@50-95", f"{metrics.get('map50_95', 0):.1%}")
                m3.metric("Precision", f"{metrics.get('precision', 0):.1%}")
                m4.metric("Recall", f"{metrics.get('recall', 0):.1%}")

                classes = meta.get("dataset", {}).get("classes", [])
                if classes:
                    st.dataframe(
                        pd.DataFrame({"Trained Classes": classes}),
                        width="stretch",
                        hide_index=True,
                    )
        else:
            st.warning(f"Using fallback weights ({settings.fallback_model_name})")

        with st.expander("Import Roboflow Dataset (.zip)"):
            zip_upload = st.file_uploader(
                "Upload YOLOv8 Dataset Archive",
                type=["zip"],
                key="vg_roboflow_zip",
            )
            if zip_upload is not None:
                from training.download_dataset import extract_dataset_zip

                target_dir = (
                    settings.datasets_dir
                    / f"{settings.roboflow_project}-v{settings.roboflow_version}"
                )
                tmp_zip = settings.datasets_dir / "uploaded_roboflow.zip"
                tmp_zip.write_bytes(zip_upload.getbuffer())
                data_yaml = extract_dataset_zip(tmp_zip, target_dir)
                st.success(f"Dataset extracted: {data_yaml.name}")

    with col_supa:
        st.markdown("#### Supabase Sync")
        if storage.supabase is not None:
            st.success(f"Connected: {settings.supabase_url}")
            b1, b2 = st.columns(2)
            if b1.button("Test Connection", width="stretch"):
                ok, msg = storage.supabase.test_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

            unsynced = storage.local.list_unsynced_violations()
            if b2.button(
                f"Sync Pending ({len(unsynced)})", width="stretch"
            ):
                synced, errs = storage.sync_pending_to_supabase()
                st.info(f"Synced {synced} record(s).")
                for err in errs:
                    st.error(err)
        else:
            st.warning("Supabase not configured; using local SQLite storage.")

    with st.expander("Road & Lane Geometry Configuration"):
        if settings.lanes_config_path.exists():
            current_json = settings.lanes_config_path.read_text(encoding="utf-8")
            edited_json = st.text_area(
                "Lane Polygons, Flow Vectors & Solid Lines",
                value=current_json,
                height=260,
                key="vg_lanes_json_editor",
            )
            if st.button("Save Geometry"):
                try:
                    parsed = json.loads(edited_json)
                    settings.lanes_config_path.write_text(
                        json.dumps(parsed, indent=2), encoding="utf-8"
                    )
                    st.success("Lane configuration saved.")
                except Exception as exc:
                    st.error(f"Invalid JSON: {exc}")
