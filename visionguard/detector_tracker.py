"""Vehicle detection (YOLOv8n) and multi-object tracking (ByteTrack)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
import yaml

from visionguard.models import TrackedVehicle, TrajectoryPoint, VehicleDetection

logger = logging.getLogger("visionguard.detector_tracker")

# Standard COCO vehicle class IDs (when using pretrained yolov8n.pt)
COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

CANONICAL_CLASS_NAMES: list[str] = [
    "car",
    "motorcycle",
    "bus",
    "truck",
    "van",
    "jeepney",
    "tricycle",
    "auto",
]
CANONICAL_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_CLASS_NAMES)}

# Canonicalize custom Roboflow class labels while preserving any extra trained classes
CLASS_ALIASES: dict[str, str] = {
    "car": "car",
    "cars": "car",
    "sedan": "car",
    "suv": "car",
    "auto": "auto",
    "bus": "bus",
    "buses": "bus",
    "truck": "truck",
    "trucks": "truck",
    "lorry": "truck",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "bike": "motorcycle",
    "two_wheeler": "motorcycle",
    "van": "van",
    "pickup": "truck",
}


class DetectorBackend(Protocol):
    """Protocol allowing YOLOv8n or test/mock backends to plug in cleanly."""

    def track_frame(self, frame: np.ndarray) -> list[VehicleDetection]: ...


def normalize_vehicle_class(raw_name: str) -> str:
    cleaned = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    return CLASS_ALIASES.get(cleaned, cleaned)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-6)


class _NumpyDetections:
    """Lightweight detection container compatible with Ultralytics BYTETracker.update()."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: Any) -> "_NumpyDetections":
        return _NumpyDetections(self.xywh[mask], self.conf[mask], self.cls[mask])


def _load_bytetrack_args(tracker_config: str) -> SimpleNamespace:
    import ultralytics

    cfg_path = Path(tracker_config)
    if not cfg_path.exists():
        cfg_path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / tracker_config
    defaults = {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.25,
        "track_buffer": 30,
        "match_thresh": 0.8,
        "fuse_score": True,
    }
    if cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        defaults.update(loaded)
    return SimpleNamespace(**defaults)


class YOLOv8ByteTrackBackend:
    """Ultralytics YOLOv8n + ByteTrack backend with optional COCO stabilization."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        confidence: float = 0.30,
        iou: float = 0.45,
        tracker_config: str = "bytetrack.yaml",
        is_custom_model: bool = False,
        device: str | None = None,
        imgsz: int = 640,
        coco_stabilizer_path: str | Path = "yolov8n.pt",
    ) -> None:
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.model_path = str(model_path)
        self.confidence = confidence
        self.iou = iou
        self.tracker_config = tracker_config
        self.is_custom_model = is_custom_model
        self.device = device
        self.imgsz = imgsz
        self.model = YOLO(self.model_path)

        self.names: dict[int, str] = {
            int(k): str(v) for k, v in (self.model.names or {}).items()
        }
        if is_custom_model or not self._looks_like_coco(self.names):
            self.allowed_class_ids: list[int] | None = None
        else:
            self.allowed_class_ids = [
                cid for cid in COCO_VEHICLE_CLASSES if cid in self.names
            ]

        # When running custom fine-tuned weights, pair with base yolov8n.pt if available locally
        # so sedans/cars are not misclassified as Van/Jeepney or dropped on unseen camera angles.
        self.coco_model: Any = None
        if self.allowed_class_ids is None and Path(str(coco_stabilizer_path)).exists():
            try:
                self.coco_model = YOLO(str(coco_stabilizer_path))
                self.coco_names: dict[int, str] = {
                    int(k): str(v) for k, v in (self.coco_model.names or {}).items()
                }
            except Exception as exc:
                logger.warning("Could not load COCO stabilizer model: %s", exc)
                self.coco_model = None

        self._tracker_args = _load_bytetrack_args(tracker_config)
        self._byte_tracker = BYTETracker(self._tracker_args)

    @staticmethod
    def _looks_like_coco(names: dict[int, str]) -> bool:
        return len(names) >= 80 and names.get(0, "").lower() == "person"

    def reset_tracker(self) -> None:
        """Reset ByteTrack state for a new video stream."""
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._byte_tracker = BYTETracker(self._tracker_args)
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            if hasattr(self.model.predictor, "trackers"):
                self.model.predictor.trackers = []

    def _predict_boxes(
        self, model: Any, names: dict[int, str], frame: np.ndarray, classes: list[int] | None
    ) -> list[tuple[tuple[float, float, float, float], float, str]]:
        kwargs: dict[str, Any] = {
            "source": frame,
            "conf": self.confidence,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if classes is not None:
            kwargs["classes"] = classes
        if self.device:
            kwargs["device"] = self.device

        res = model.predict(**kwargs)
        out: list[tuple[tuple[float, float, float, float], float, str]] = []
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return out

        boxes = res[0].boxes
        for xyxy, conf, cls_id in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)
        ):
            raw = names.get(int(cls_id), f"class_{cls_id}")
            out.append(((float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])), float(conf), normalize_vehicle_class(raw)))
        return out

    def _fuse_detections(
        self,
        custom_dets: list[tuple[tuple[float, float, float, float], float, str]],
        coco_dets: list[tuple[tuple[float, float, float, float], float, str]],
        frame_width: int = 1280,
    ) -> list[tuple[tuple[float, float, float, float], float, str]]:
        """Combine COCO vehicle detections with custom Roboflow detections cleanly."""
        if not coco_dets:
            return custom_dets

        # Deduplicate overlapping COCO predictions on the same vehicle (e.g., car + truck on a utility truck)
        deduped_coco: list[tuple[tuple[float, float, float, float], float, str]] = []
        for box, conf, cls_name in sorted(coco_dets, key=lambda d: d[1], reverse=True):
            bw_box = box[2] - box[0]
            bh_box = box[3] - box[1]
            is_tall_heavy = bh_box >= bw_box * 1.15
            merged = False
            for idx, (e_box, e_conf, e_cls) in enumerate(deduped_coco):
                if _box_iou(box, e_box) >= 0.65:
                    if e_cls == "car" and cls_name in ("truck", "bus") and (
                        conf >= e_conf - 0.12
                        or (is_tall_heavy and conf >= 0.30 and e_conf < 0.65)
                    ):
                        deduped_coco[idx] = (e_box, max(e_conf, conf), cls_name)
                    merged = True
                    break
            if not merged:
                deduped_coco.append((box, conf, cls_name))

        fused: list[tuple[tuple[float, float, float, float], float, str]] = []
        for c_box, c_conf, c_cls in deduped_coco:
            best_cls = c_cls
            best_conf = c_conf
            for r_box, r_conf, r_cls in custom_dets:
                if _box_iou(c_box, r_box) >= 0.45:
                    if r_cls in ("jeepney", "tricycle", "auto") and r_conf >= 0.72 and c_conf < 0.75:
                        best_cls = r_cls
                        best_conf = max(c_conf, r_conf)
                    elif c_cls == "car" and r_cls in ("truck", "bus") and r_conf >= 0.45 and c_conf < 0.72:
                        best_cls = r_cls
                        best_conf = max(c_conf, r_conf)
                    elif c_cls == "bus" and r_cls == "car" and c_conf < 0.50 and r_conf >= c_conf + 0.05:
                        best_cls = "car"
                        best_conf = max(c_conf, r_conf)
                    elif r_cls == c_cls:
                        best_conf = max(c_conf, r_conf)
                    break

            # COCO has no 'van' class and classifies compact tall vans as 'bus' when head-on.
            bw = c_box[2] - c_box[0]
            bh = c_box[3] - c_box[1]
            max_van_w = 0.22 * max(1, frame_width)
            if (
                best_cls == "bus"
                and c_conf < 0.78
                and bw < max_van_w
                and bh >= bw * 0.85
            ):
                best_cls = "van"

            fused.append((c_box, best_conf, best_cls))

        # Add distinct vehicles caught only by custom model with high confidence,
        # normalizing passenger 'van' predictions to 'car' to avoid mislabeling SUVs/MPVs.
        for r_box, r_conf, r_cls in custom_dets:
            if r_conf < 0.65:
                continue
            resolved_cls = "car" if r_cls == "van" else r_cls
            if not any(_box_iou(r_box, f_box) >= 0.35 for f_box, _, _ in fused):
                fused.append((r_box, r_conf, resolved_cls))
        return fused

    def track_frame(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Run YOLOv8n detection (with optional COCO stabilization) + ByteTrack association."""
        primary_dets = self._predict_boxes(
            self.model, self.names, frame, self.allowed_class_ids
        )
        if self.coco_model is not None:
            coco_classes = [cid for cid in COCO_VEHICLE_CLASSES if cid in self.coco_names]
            coco_dets = self._predict_boxes(
                self.coco_model, self.coco_names, frame, coco_classes
            )
            combined = self._fuse_detections(
                primary_dets, coco_dets, frame_width=frame.shape[1]
            )
        else:
            combined = primary_dets

        if not combined:
            # Advance ByteTrack age even on empty frames
            empty = _NumpyDetections(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
            self._byte_tracker.update(empty, img=frame)
            return []

        xywh_list = []
        conf_list = []
        cls_list = []
        id_to_name: dict[int, str] = {}
        for box, conf, cls_name in combined:
            x1, y1, x2, y2 = box
            xywh_list.append([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1])
            conf_list.append(conf)
            if cls_name not in CANONICAL_TO_ID:
                CANONICAL_TO_ID[cls_name] = len(CANONICAL_CLASS_NAMES)
                CANONICAL_CLASS_NAMES.append(cls_name)
            cid = CANONICAL_TO_ID[cls_name]
            cls_list.append(cid)
            id_to_name[cid] = cls_name

        det_batch = _NumpyDetections(
            np.array(xywh_list, dtype=np.float32),
            np.array(conf_list, dtype=np.float32),
            np.array(cls_list, dtype=np.float32),
        )
        tracks_out = self._byte_tracker.update(det_batch, img=frame)
        detections: list[VehicleDetection] = []
        for row in tracks_out:
            x1, y1, x2, y2, track_id, score, cls_id = row[:7]
            cid = int(cls_id)
            detections.append(
                VehicleDetection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=float(score),
                    class_id=cid,
                    class_name=id_to_name.get(cid, CANONICAL_CLASS_NAMES[cid] if cid < len(CANONICAL_CLASS_NAMES) else "car"),
                    track_id=int(track_id),
                )
            )
        return detections


class VehicleTrackerManager:
    """Maintains per-vehicle trajectories, velocity vectors, class votes, and counts."""

    def __init__(
        self,
        backend: DetectorBackend,
        max_trajectory_len: int = 90,
        stale_track_seconds: float = 8.0,
    ) -> None:
        self.backend = backend
        self.max_trajectory_len = max_trajectory_len
        self.stale_track_seconds = stale_track_seconds

        self.tracks: dict[int, TrackedVehicle] = {}
        self.unique_class_by_id: dict[int, str] = {}
        self._class_votes: dict[int, dict[str, float]] = {}
        self._next_fallback_id: int = 100_000

    def reset(self) -> None:
        self.tracks.clear()
        self.unique_class_by_id.clear()
        self._class_votes.clear()
        self._next_fallback_id = 100_000
        if hasattr(self.backend, "reset_tracker"):
            self.backend.reset_tracker()  # type: ignore[attr-defined]

    def update(
        self, frame: np.ndarray, frame_idx: int, timestamp_sec: float
    ) -> list[TrackedVehicle]:
        """Detect & track vehicles in frame, returning currently active TrackedVehicles."""
        detections = self.backend.track_frame(frame)
        active: list[TrackedVehicle] = []

        for det in detections:
            tid = det.track_id
            if tid is None:
                tid = self._next_fallback_id
                self._next_fallback_id += 1

            votes = self._class_votes.setdefault(tid, {})
            votes[det.class_name] = votes.get(det.class_name, 0.0) + max(det.confidence, 0.1)
            stable_class = max(votes.items(), key=lambda kv: kv[1])[0]

            cx, cy = det.center
            bx, by = det.bottom_center
            point = TrajectoryPoint(
                x=cx,
                y=cy,
                bottom_x=bx,
                bottom_y=by,
                timestamp_sec=timestamp_sec,
                frame_idx=frame_idx,
            )

            if tid not in self.tracks:
                tv = TrackedVehicle(
                    track_id=tid,
                    class_name=stable_class,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    first_seen_sec=timestamp_sec,
                    last_seen_sec=timestamp_sec,
                    trajectory=[point],
                )
                self.tracks[tid] = tv
            else:
                tv = self.tracks[tid]
                tv.class_name = stable_class
                tv.confidence = det.confidence
                tv.bbox = det.bbox
                tv.last_seen_sec = timestamp_sec
                tv.trajectory.append(point)
                if len(tv.trajectory) > self.max_trajectory_len:
                    tv.trajectory = tv.trajectory[-self.max_trajectory_len :]

            self.unique_class_by_id[tid] = tv.class_name
            self._update_kinematics(tv)
            active.append(tv)

        self._prune_stale_tracks(timestamp_sec)
        return active

    @staticmethod
    def _update_kinematics(tv: TrackedVehicle) -> None:
        """Compute smoothed velocity vector (vx, vy) and speed in px/sec."""
        if len(tv.trajectory) < 2:
            tv.velocity = (0.0, 0.0)
            tv.speed_px_per_sec = 0.0
            return

        lookback = min(len(tv.trajectory) - 1, 8)
        p_old = tv.trajectory[-1 - lookback]
        p_new = tv.trajectory[-1]
        dt = max(p_new.timestamp_sec - p_old.timestamp_sec, 1e-3)
        vx = (p_new.bottom_x - p_old.bottom_x) / dt
        vy = (p_new.bottom_y - p_old.bottom_y) / dt
        tv.velocity = (vx, vy)
        tv.speed_px_per_sec = math.hypot(vx, vy)

    def _prune_stale_tracks(self, current_ts: float) -> None:
        stale_ids = [
            tid
            for tid, tv in self.tracks.items()
            if (current_ts - tv.last_seen_sec) > self.stale_track_seconds
        ]
        for tid in stale_ids:
            del self.tracks[tid]

    def get_vehicle_counts_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for cls_name in self.unique_class_by_id.values():
            counts[cls_name] = counts.get(cls_name, 0) + 1
        return counts

    @property
    def total_unique_vehicles(self) -> int:
        return len(self.unique_class_by_id)
