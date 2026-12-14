"""Automatic Number Plate Recognition (ANPR) using YOLO localization + EasyOCR."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visionguard.models import TrackedVehicle

logger = logging.getLogger("visionguard.anpr")

PLATE_CLEAN_RE = re.compile(r"[^A-Z0-9]")


def clean_plate_text(raw_text: str) -> str:
    """Normalize OCR text into clean uppercase alphanumeric license plate format."""
    cleaned = PLATE_CLEAN_RE.sub("", raw_text.upper())
    if 4 <= len(cleaned) <= 10:
        return cleaned
    return ""


def preprocess_plate_gray(plate_bgr: np.ndarray) -> np.ndarray:
    """Upscale and convert a license plate crop to clean grayscale for OCR."""
    if plate_bgr.size == 0:
        return plate_bgr
    h, w = plate_bgr.shape[:2]
    scale = 3.0 if w < 160 else 2.0
    upscaled = cv2.resize(
        plate_bgr,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    return cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)


def preprocess_plate_crop(plate_bgr: np.ndarray) -> np.ndarray:
    """Upscale and enhance contrast on a license plate crop for OCR."""
    gray = preprocess_plate_gray(plate_bgr)
    if gray.size == 0:
        return gray
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(filtered)


class ANPRProcessor:
    """Extracts license plate crops (YOLO or morphological OpenCV) and runs EasyOCR."""

    def __init__(
        self,
        plate_model_path: Path | None = None,
        enabled: bool = True,
        min_ocr_confidence: float = 0.12,
    ) -> None:
        self.plate_model_path = plate_model_path
        self.enabled = enabled
        self.min_ocr_confidence = min_ocr_confidence

        self._reader: Any = None
        self._reader_init_failed: bool = False
        self._plate_yolo: Any = None
        self._plate_yolo_checked: bool = False

    def _ensure_plate_yolo(self) -> Any:
        if self._plate_yolo_checked:
            return self._plate_yolo
        self._plate_yolo_checked = True
        if self.plate_model_path and self.plate_model_path.exists():
            try:
                from ultralytics import YOLO

                self._plate_yolo = YOLO(str(self.plate_model_path))
                logger.info("Loaded YOLO plate model: %s", self.plate_model_path)
            except Exception as exc:
                logger.warning("Failed to load YOLO plate model: %s", exc)
        return self._plate_yolo

    def _ensure_ocr_reader(self) -> Any:
        if not self.enabled or self._reader_init_failed:
            return None
        if self._reader is not None:
            return self._reader
        try:
            import easyocr
            import torch

            self._reader = easyocr.Reader(
                ["en"], gpu=torch.cuda.is_available(), verbose=False
            )
            return self._reader
        except Exception as exc:
            logger.warning("EasyOCR initialization unavailable: %s", exc)
            self._reader_init_failed = True
            return None

    def localize_plate_candidates(
        self, vehicle_crop: np.ndarray
    ) -> list[np.ndarray]:
        """Find candidate plate sub-images using YOLO plate detector or OpenCV contour heuristics."""
        if vehicle_crop.size == 0:
            return []

        yolo_plate = self._ensure_plate_yolo()
        if yolo_plate is not None:
            try:
                results = yolo_plate.predict(
                    vehicle_crop, imgsz=320, conf=0.22, verbose=False
                )
                crops: list[np.ndarray] = []
                if results and results[0].boxes is not None:
                    h, w = vehicle_crop.shape[:2]
                    for box in results[0].boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = (int(v) for v in box)
                        pw, ph = max(1, x2 - x1), max(1, y2 - y1)
                        x1 = max(0, x1 - int(pw * 0.18))
                        x2 = min(w, x2 + int(pw * 0.18))
                        y1 = max(0, y1 - int(ph * 0.22))
                        y2 = min(h, y2 + int(ph * 0.22))
                        if x2 > x1 + 18 and y2 > y1 + 8:
                            crops.append(vehicle_crop[y1:y2, x1:x2])
                return crops
            except Exception as exc:
                logger.debug("YOLO plate detection error: %s", exc)

        # OpenCV heuristic localization in lower 65% of vehicle bounding box
        vh, vw = vehicle_crop.shape[:2]
        if vh < 24 or vw < 32:
            return [vehicle_crop]

        y_start = int(vh * 0.35)
        lower_roi = vehicle_crop[y_start:vh, :]
        gray = cv2.cvtColor(lower_roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.bilateralFilter(gray, 7, 50, 50)
        grad_x = cv2.Sobel(blurred, cv2.CV_8U, 1, 0, ksize=3)
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates: list[tuple[int, np.ndarray]] = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if ch <= 0 or cw < 24 or ch < 8:
                continue
            aspect = cw / float(ch)
            area = cw * ch
            if 1.8 <= aspect <= 6.5 and area >= 220:
                pad_x = max(2, int(cw * 0.08))
                pad_y = max(2, int(ch * 0.15))
                rx1 = max(0, x - pad_x)
                ry1 = max(0, y - pad_y)
                rx2 = min(lower_roi.shape[1], x + cw + pad_x)
                ry2 = min(lower_roi.shape[0], y + ch + pad_y)
                candidates.append((area, lower_roi[ry1:ry2, rx1:rx2]))

        candidates.sort(key=lambda item: item[0], reverse=True)
        top_crops = [c[1] for c in candidates[:3]]
        # Always include the lower region as final fallback for EasyOCR
        top_crops.append(lower_roi)
        return top_crops

    def read_plate_from_crop(
        self, vehicle_crop: np.ndarray
    ) -> tuple[str, float, np.ndarray | None]:
        """Run localization + EasyOCR and return (plate_text, confidence, plate_crop)."""
        if not self.enabled or vehicle_crop.size == 0:
            return "UNKNOWN", 0.0, None

        reader = self._ensure_ocr_reader()
        if reader is None:
            return "UNKNOWN", 0.0, None

        candidates = self.localize_plate_candidates(vehicle_crop)
        best_text = "UNKNOWN"
        best_conf = 0.0
        best_crop: np.ndarray | None = None

        for crop in candidates:
            # Try clean upscaled grayscale first (preserves yellow/colored plates), then CLAHE fallback
            variants = [preprocess_plate_gray(crop), preprocess_plate_crop(crop)]
            for idx_var, processed in enumerate(variants):
                try:
                    ocr_results = reader.readtext(
                        processed,
                        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
                        detail=1,
                    )
                except Exception as exc:
                    logger.debug("EasyOCR readtext failed: %s", exc)
                    continue

                if not ocr_results:
                    continue

                combined_parts: list[str] = []
                confs: list[float] = []
                for _, text, conf in ocr_results:
                    cleaned_piece = PLATE_CLEAN_RE.sub("", str(text).upper())
                    if cleaned_piece and float(conf) >= self.min_ocr_confidence:
                        combined_parts.append(cleaned_piece)
                        confs.append(float(conf))

                joined = clean_plate_text("".join(combined_parts))
                if joined and confs:
                    avg_conf = sum(confs) / len(confs)
                    if avg_conf > best_conf:
                        best_conf = avg_conf
                        best_text = joined
                        best_crop = crop.copy()
                if idx_var == 0 and (best_conf >= 0.35 or bool(ocr_results)):
                    break

        return best_text, float(best_conf), best_crop

    def enrich_tracked_vehicle(
        self,
        frame: np.ndarray,
        tv: TrackedVehicle,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> tuple[str, float, np.ndarray | None]:
        """Extract vehicle crop from frame, run ANPR, and update multi-frame plate voting."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox if bbox is not None else tv.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 + 10 or y2 <= y1 + 10:
            return tv.best_plate_number, tv.best_plate_confidence, tv.best_plate_crop

        vehicle_crop = frame[y1:y2, x1:x2]
        plate_text, conf, plate_crop = self.read_plate_from_crop(vehicle_crop)

        if plate_text != "UNKNOWN" and conf > 0.0:
            votes = tv.plate_votes.setdefault(plate_text, [])
            votes.append(conf)

            # Pick plate with highest weighted score (frequency * mean confidence)
            best_label = tv.best_plate_number
            best_score = -1.0
            best_mean_conf = 0.0
            for label, scores in tv.plate_votes.items():
                mean_c = sum(scores) / len(scores)
                score = mean_c * (1.0 + 0.15 * (len(scores) - 1))
                if score > best_score:
                    best_score = score
                    best_label = label
                    best_mean_conf = mean_c

            tv.best_plate_number = best_label
            tv.best_plate_confidence = round(best_mean_conf, 3)
            if plate_text == best_label and plate_crop is not None:
                tv.best_plate_crop = plate_crop

        return tv.best_plate_number, tv.best_plate_confidence, tv.best_plate_crop
