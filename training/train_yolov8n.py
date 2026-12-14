"""Train or fine-tune YOLOv8n on Roboflow Vehicles Dataset - Version 1."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from training.download_dataset import download_roboflow_dataset, normalize_data_yaml

logger = logging.getLogger("visionguard.training.train")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def train_yolov8n(
    data_yaml: Path,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    base_weights: str = "yolov8n.pt",
    device: str | None = None,
    patience: int = 15,
    lr0: float = 0.01,
    run_name: str = "visionguard_yolov8n",
    export_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Fine-tune YOLOv8n and copy best weights to models/visionguard_yolov8n.pt."""
    settings = get_settings()
    data_yaml = normalize_data_yaml(data_yaml.parent if data_yaml.is_file() else data_yaml)
    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}

    resolved_device = device or ("0" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Starting YOLOv8n fine-tuning | data=%s | epochs=%d | imgsz=%d | batch=%d | device=%s",
        data_yaml,
        epochs,
        imgsz,
        batch,
        resolved_device,
    )

    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        patience=patience,
        lr0=lr0,
        project=str(settings.runs_dir / "detect"),
        name=run_name,
        exist_ok=True,
        resume=resume,
        pretrained=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (settings.runs_dir / "detect" / run_name)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    source_weights = best_pt if best_pt.exists() else last_pt

    target_weights = export_path or settings.custom_model_path
    target_weights.parent.mkdir(parents=True, exist_ok=True)
    if source_weights.exists():
        shutil.copy2(source_weights, target_weights)
        logger.info("Exported fine-tuned weights to %s", target_weights)

    # Run validation on best weights
    eval_model = YOLO(str(target_weights if target_weights.exists() else source_weights))
    val_metrics = eval_model.val(data=str(data_yaml), imgsz=imgsz, device=resolved_device)

    metrics_dict: dict[str, Any] = {
        "model_path": str(target_weights),
        "base_weights": base_weights,
        "dataset": {
            "source": "https://app.roboflow.com/sainaik-fkk3k/vehicles-qz09z7v5gy/1",
            "workspace": settings.roboflow_workspace,
            "project": settings.roboflow_project,
            "version": settings.roboflow_version,
            "license": "CC BY 4.0",
            "classes": data_cfg.get("names", {}),
        },
        "training": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": resolved_device,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        "metrics": {
            "map50": float(getattr(val_metrics.box, "map50", 0.0)),
            "map50_95": float(getattr(val_metrics.box, "map", 0.0)),
            "precision": float(getattr(val_metrics.box, "mp", 0.0)),
            "recall": float(getattr(val_metrics.box, "mr", 0.0)),
        },
    }

    meta_path = target_weights.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    logger.info("Saved model metadata to %s", meta_path)
    return metrics_dict


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n on Roboflow Vehicles Dataset v1")
    parser.add_argument("--data", type=Path, default=None, help="Path to data.yaml (downloads from Roboflow if omitted)")
    parser.add_argument("--api-key", default=settings.roboflow_api_key, help="Roboflow API key")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--base-weights", default="yolov8n.pt")
    parser.add_argument("--device", default=None, help="'cpu', '0', etc.")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--name", default="visionguard_yolov8n")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data_yaml = args.data
    if data_yaml is None:
        dataset_root = settings.datasets_dir / f"{settings.roboflow_project}-v{settings.roboflow_version}"
        candidates = sorted(dataset_root.rglob("data.yaml")) if dataset_root.exists() else []
        if candidates:
            data_yaml = candidates[0]
        else:
            data_yaml = download_roboflow_dataset(
                api_key=args.api_key,
                workspace=settings.roboflow_workspace,
                project=settings.roboflow_project,
                version=settings.roboflow_version,
            )

    summary = train_yolov8n(
        data_yaml=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        base_weights=args.base_weights,
        device=args.device,
        patience=args.patience,
        lr0=args.lr0,
        run_name=args.name,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
