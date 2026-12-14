"""Professional Excel (.xlsx) evidence report generator for VisionGuard violations."""

from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage


def _format_violation_type(raw: str) -> str:
    return str(raw or "").replace("_", " ").title()


def _make_thumbnail_stream(image_path: str | None, max_size: tuple[int, int] = (180, 102)) -> io.BytesIO | None:
    if not image_path:
        return None
    p = Path(image_path)
    if not p.exists():
        return None
    try:
        with PILImage.open(p) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail(max_size, PILImage.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            buf.seek(0)
            return buf
    except Exception:
        return None


def build_evidence_excel(
    records: list[dict[str, Any]],
    include_thumbnails: bool = True,
) -> bytes:
    """Build a styled multi-sheet Excel workbook containing violation records and evidence."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Violation Evidence"
    ws.views.sheetView[0].showGridLines = True

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    stripe_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    summary_fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="0F172A")
    link_font = Font(name="Calibri", size=10, color="2563EB", underline="single")
    bold_font = Font(name="Calibri", size=10, bold=True, color="0F172A")

    thin_side = Side(style="thin", color="E2E8F0")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    headers = [
        "Violation ID",
        "Detected At (UTC)",
        "Violation Type",
        "Vehicle ID",
        "Vehicle Class",
        "License Plate",
        "Plate Confidence",
        "Lane ID",
        "Source",
        "Video Time (s)",
        "Speed (px/s)",
        "Review Status",
        "Evidence Preview",
        "Snapshot Link",
        "Video Clip Link",
        "Plate Crop Link",
        "Details",
    ]

    ws.append(headers)
    ws.row_dimensions[1].height = 28
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = cell_border

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(1, len(records) + 1)}"

    for idx, rec in enumerate(records, start=2):
        meta = rec.get("metadata") or {}
        details_str = (
            ", ".join(f"{k}: {v}" for k, v in meta.items())
            if isinstance(meta, dict)
            else json.dumps(meta)
        )
        snap_link = rec.get("image_url") or rec.get("image_path") or ""
        clip_link = rec.get("clip_url") or rec.get("clip_path") or ""
        plate_link = rec.get("plate_image_url") or rec.get("plate_image_path") or ""

        row_values = [
            rec.get("violation_id", ""),
            rec.get("detected_at", ""),
            _format_violation_type(rec.get("violation_type", "")),
            int(rec.get("vehicle_id") or 0),
            str(rec.get("vehicle_type", "")).title(),
            rec.get("plate_number", "UNKNOWN"),
            float(rec.get("plate_confidence") or 0.0),
            rec.get("lane_id") or "N/A",
            rec.get("source_name") or "",
            round(float(rec.get("video_timestamp_sec") or 0.0), 2),
            round(float(rec.get("speed_px_per_sec") or 0.0), 1),
            str(rec.get("review_status", "unverified")).replace("_", " ").title(),
            "",
            snap_link,
            clip_link,
            plate_link,
            details_str,
        ]
        ws.append(row_values)

        thumb_stream = (
            _make_thumbnail_stream(rec.get("image_path")) if include_thumbnails else None
        )
        ws.row_dimensions[idx].height = 82 if thumb_stream is not None else 22

        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=idx, column=col_idx)
            c.font = body_font
            c.border = cell_border
            c.alignment = Alignment(vertical="center", wrap_text=(col_idx == len(headers)))
            if idx % 2 == 0:
                c.fill = stripe_fill

        ws.cell(row=idx, column=7).number_format = "0.0%"
        ws.cell(row=idx, column=10).number_format = "0.00"
        ws.cell(row=idx, column=11).number_format = "0.0"

        for link_col, target in ((14, snap_link), (15, clip_link), (16, plate_link)):
            lc = ws.cell(row=idx, column=link_col)
            if target:
                if str(target).startswith(("http://", "https://")):
                    lc.hyperlink = str(target)
                elif Path(str(target)).exists():
                    lc.hyperlink = Path(str(target)).resolve().as_uri()
                lc.value = "Open Evidence"
                lc.font = link_font
                lc.alignment = Alignment(horizontal="center", vertical="center")
            else:
                lc.value = "—"
                lc.alignment = Alignment(horizontal="center", vertical="center")

        if thumb_stream is not None:
            xl_img = XLImage(thumb_stream)
            xl_img.width = 148
            xl_img.height = 84
            ws.add_image(xl_img, f"M{idx}")
        else:
            ws.cell(row=idx, column=13).value = "External / N/A"
            ws.cell(row=idx, column=13).alignment = Alignment(
                horizontal="center", vertical="center"
            )

    col_widths = {
        1: 22,
        2: 26,
        3: 24,
        4: 11,
        5: 14,
        6: 16,
        7: 16,
        8: 18,
        9: 20,
        10: 14,
        11: 14,
        12: 15,
        13: 24,
        14: 16,
        15: 16,
        16: 16,
        17: 34,
    }
    for col_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # Summary sheet
    ws_sum = wb.create_sheet(title="Summary")
    ws_sum.views.sheetView[0].showGridLines = True
    ws_sum.append(["VisionGuard Violation Evidence Summary", ""])
    ws_sum["A1"].font = Font(name="Calibri", size=13, bold=True, color="0F172A")
    ws_sum.append([])

    total = len(records)
    recognized = sum(
        1 for r in records if (r.get("plate_number") or "UNKNOWN") != "UNKNOWN"
    )
    anpr_rate = (recognized / total) if total else 0.0

    overview_rows = [
        ("Total Violations", total),
        ("Plates Recognized (ANPR)", recognized),
        ("ANPR Recognition Rate", anpr_rate),
    ]
    ws_sum.append(["Metric", "Value"])
    for c_i in (1, 2):
        ws_sum.cell(row=3, column=c_i).fill = header_fill
        ws_sum.cell(row=3, column=c_i).font = header_font
    for metric_name, metric_val in overview_rows:
        ws_sum.append([metric_name, metric_val])
    ws_sum["B6"].number_format = "0.0%"

    def _write_breakdown(title: str, counter: Counter[str]) -> None:
        ws_sum.append([])
        start_r = ws_sum.max_row + 1
        ws_sum.append([title, "Count"])
        for c_i in (1, 2):
            ws_sum.cell(row=start_r, column=c_i).fill = summary_fill
            ws_sum.cell(row=start_r, column=c_i).font = bold_font
        for k, v in counter.most_common():
            ws_sum.append([k, v])

    _write_breakdown(
        "Violations by Type",
        Counter(_format_violation_type(r.get("violation_type", "unknown")) for r in records),
    )
    _write_breakdown(
        "Violations by Vehicle Class",
        Counter(str(r.get("vehicle_type", "unknown")).title() for r in records),
    )
    _write_breakdown(
        "Violations by Review Status",
        Counter(str(r.get("review_status", "unverified")).replace("_", " ").title() for r in records),
    )

    ws_sum.column_dimensions["A"].width = 32
    ws_sum.column_dimensions["B"].width = 18

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
