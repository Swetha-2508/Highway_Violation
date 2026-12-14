"""Central configuration and environment management for VisionGuard."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Lightweight .env loader so settings work with or without python-dotenv."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path, override=False)
        return
    except Exception:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _configure_runtime_dirs() -> None:
    """Ensure Ultralytics, Matplotlib, and caches write to project-local writable directories if needed."""
    ultralytics_dir = PROJECT_ROOT / ".ultralytics"
    ultralytics_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ultralytics_dir))
    mpl_dir = PROJECT_ROOT / ".matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))


@dataclass
class Settings:
    """Runtime settings for VisionGuard."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    evidence_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "evidence")
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")
    datasets_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "datasets")
    runs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "runs")
    lanes_config_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "config" / "lanes_default.json"
    )

    # Roboflow dataset details (Vehicles Dataset - Version 1, CC BY 4.0)
    roboflow_api_key: str = ""
    roboflow_workspace: str = "sainaik-fkk3k"
    roboflow_project: str = "vehicles-qz09z7v5gy"
    roboflow_version: int = 1

    # Model paths
    custom_model_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "visionguard_yolov8n.pt"
    )
    fallback_model_name: str = "yolov8n.pt"
    plate_model_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "license_plate_yolov8n.pt"
    )

    # Supabase configuration
    supabase_url: str = ""
    supabase_key: str = ""
    supabase_bucket: str = "violation-evidence"

    # Processing defaults
    target_width: int = 1280
    target_height: int = 720
    detection_confidence: float = 0.25
    detection_iou: float = 0.45
    tracker_config: str = "bytetrack.yaml"
    pre_violation_seconds: float = 2.0
    post_violation_seconds: float = 2.0
    violation_cooldown_seconds: float = 10.0
    emergency_dwell_seconds: float = 1.0
    wrong_way_min_displacement_px: float = 35.0
    wrong_way_confirm_frames: int = 5
    anpr_enabled: bool = True

    def ensure_directories(self) -> None:
        """Create required local directories if missing."""
        for directory in (
            self.data_dir,
            self.evidence_dir,
            self.evidence_dir / "images",
            self.evidence_dir / "clips",
            self.evidence_dir / "plates",
            self.models_dir,
            self.datasets_dir,
            self.runs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def active_vehicle_model(self) -> str:
        """Return fine-tuned model path if available, else fallback model."""
        if self.custom_model_path.exists():
            return str(self.custom_model_path)
        return self.fallback_model_name

    @property
    def has_custom_model(self) -> bool:
        return self.custom_model_path.exists()

    @property
    def has_supabase_config(self) -> bool:
        return bool(
            self.supabase_url
            and self.supabase_key
            and "your-project-ref" not in self.supabase_url
            and "your_supabase" not in self.supabase_key
        )

    @property
    def sqlite_db_path(self) -> Path:
        return self.data_dir / "visionguard.db"

    def load_lane_presets(self) -> dict[str, Any]:
        """Load lane geometry presets JSON."""
        if self.lanes_config_path.exists():
            return json.loads(self.lanes_config_path.read_text(encoding="utf-8"))
        return {}


def get_settings(env_file: Path | None = None) -> Settings:
    """Build Settings from environment variables and optional .env file."""
    _load_dotenv(env_file or (PROJECT_ROOT / ".env"))
    _configure_runtime_dirs()

    def _resolve_path(env_val: str | None, default_rel: str) -> Path:
        raw = env_val or default_rel
        p = Path(raw)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def _normalize_supabase_url(raw_url: str) -> str:
        cleaned = raw_url.strip().rstrip("/")
        for suffix in ("/rest/v1", "/storage/v1", "/auth/v1"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len(suffix)].rstrip("/")
        return cleaned

    settings = Settings(
        data_dir=_resolve_path(os.getenv("VISIONGUARD_DATA_DIR"), "data"),
        evidence_dir=_resolve_path(os.getenv("VISIONGUARD_EVIDENCE_DIR"), "evidence"),
        roboflow_api_key=os.getenv("ROBOFLOW_API_KEY", "").strip(),
        roboflow_workspace=os.getenv("ROBOFLOW_WORKSPACE", "sainaik-fkk3k").strip(),
        roboflow_project=os.getenv("ROBOFLOW_PROJECT", "vehicles-qz09z7v5gy").strip(),
        roboflow_version=int(os.getenv("ROBOFLOW_VERSION", "1")),
        custom_model_path=_resolve_path(
            os.getenv("VISIONGUARD_MODEL_PATH"), "models/visionguard_yolov8n.pt"
        ),
        fallback_model_name=os.getenv("VISIONGUARD_FALLBACK_MODEL", "yolov8n.pt").strip(),
        plate_model_path=_resolve_path(
            os.getenv("VISIONGUARD_PLATE_MODEL_PATH"),
            "models/license_plate_yolov8n.pt",
        ),
        supabase_url=_normalize_supabase_url(os.getenv("SUPABASE_URL", "")),
        supabase_key=os.getenv("SUPABASE_KEY", "").strip(),
        supabase_bucket=os.getenv("SUPABASE_STORAGE_BUCKET", "violation-evidence").strip(),
    )
    settings.ensure_directories()
    return settings
