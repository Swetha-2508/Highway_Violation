"""Download and prepare Roboflow Vehicles Dataset - Version 1 (YOLOv8 format).

Dataset: https://app.roboflow.com/sainaik-fkk3k/vehicles-qz09z7v5gy/1
Workspace: sainaik-fkk3k
Project: vehicles-qz09z7v5gy
Version: 1
License: CC BY 4.0
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import zipfile
from pathlib import Path
from typing import Any

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings

logger = logging.getLogger("visionguard.training.download")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def normalize_data_yaml(dataset_dir: Path) -> Path:
    """Ensure data.yaml has valid absolute paths for Ultralytics on Windows/Linux."""
    data_yaml_path = dataset_dir / "data.yaml"
    if not data_yaml_path.exists():
        candidates = list(dataset_dir.rglob("data.yaml"))
        if not candidates:
            raise FileNotFoundError(f"data.yaml not found in {dataset_dir}")
        data_yaml_path = candidates[0]
        dataset_dir = data_yaml_path.parent

    data: dict[str, Any] = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
    data["path"] = str(dataset_dir.resolve())

    for split in ("train", "val", "test"):
        split_val = data.get(split)
        if not split_val:
            # Check standard folder names
            for candidate_name in (split, "valid" if split == "val" else split):
                cand_images = dataset_dir / candidate_name / "images"
                if cand_images.exists():
                    data[split] = str(cand_images.resolve())
                    break
            continue

        # Normalize Roboflow relative paths like '../train/images' or 'train/images'
        cleaned = str(split_val).replace("../", "").replace("..\\", "")
        candidate = (dataset_dir / cleaned).resolve()
        if not candidate.exists() and split == "val":
            valid_images = (dataset_dir / "valid" / "images").resolve()
            if valid_images.exists():
                candidate = valid_images
        if candidate.exists():
            data[split] = str(candidate)

    data_yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    logger.info(
        "Validated data.yaml at %s (classes=%s)",
        data_yaml_path,
        data.get("names"),
    )
    return data_yaml_path


def extract_dataset_zip(zip_bytes_or_path: bytes | Path, target_dir: Path) -> Path:
    """Extract a Roboflow YOLOv8 zip export into target_dir and normalize data.yaml."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(zip_bytes_or_path, Path):
        with zipfile.ZipFile(zip_bytes_or_path, "r") as zf:
            zf.extractall(target_dir)
    else:
        with zipfile.ZipFile(io.BytesIO(zip_bytes_or_path), "r") as zf:
            zf.extractall(target_dir)
    return normalize_data_yaml(target_dir)


def download_roboflow_dataset(
    api_key: str,
    workspace: str = "sainaik-fkk3k",
    project: str = "vehicles-qz09z7v5gy",
    version: int = 1,
    output_dir: Path | None = None,
) -> Path:
    """Download the Roboflow YOLOv8 dataset using roboflow SDK or REST API."""
    if not api_key or "your_roboflow" in api_key:
        raise ValueError(
            "A valid ROBOFLOW_API_KEY is required to download the dataset from Roboflow. "
            "Set ROBOFLOW_API_KEY in .env or pass --api-key, or provide --zip-path for a manual export."
        )

    settings = get_settings()
    target_dir = output_dir or (settings.datasets_dir / f"{project}-v{version}")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Try official roboflow SDK first if installed
    try:
        from roboflow import Roboflow  # type: ignore

        logger.info("Downloading %s/%s/%s via Roboflow SDK...", workspace, project, version)
        rf = Roboflow(api_key=api_key)
        rf_project = rf.workspace(workspace).project(project)
        dataset = rf_project.version(version).download("yolov8", location=str(target_dir))
        return normalize_data_yaml(Path(dataset.location))
    except ImportError:
        logger.info("roboflow SDK not installed; falling back to Roboflow REST API...")
    except Exception as exc:
        logger.warning("Roboflow SDK download failed (%s); trying REST API...", exc)

    meta_url = (
        f"https://api.roboflow.com/{workspace}/{project}/{version}/yolov8"
        f"?api_key={api_key}"
    )
    logger.info("Requesting export metadata from Roboflow REST API...")
    resp = requests.get(meta_url, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    export_link = payload.get("export", {}).get("link")
    if not export_link:
        raise RuntimeError(f"Roboflow API did not return an export link: {payload}")

    logger.info("Downloading dataset archive...")
    zip_resp = requests.get(export_link, timeout=300)
    zip_resp.raise_for_status()
    return extract_dataset_zip(zip_resp.content, target_dir)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Download/prepare Roboflow Vehicles Dataset v1 (CC BY 4.0) for YOLOv8n"
    )
    parser.add_argument("--api-key", default=settings.roboflow_api_key, help="Roboflow API key")
    parser.add_argument("--workspace", default=settings.roboflow_workspace)
    parser.add_argument("--project", default=settings.roboflow_project)
    parser.add_argument("--version", type=int, default=settings.roboflow_version)
    parser.add_argument("--zip-path", type=Path, default=None, help="Path to manually downloaded YOLOv8 zip")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.zip_path:
        target = args.output_dir or (settings.datasets_dir / f"{args.project}-v{args.version}")
        data_yaml = extract_dataset_zip(args.zip_path, target)
    else:
        data_yaml = download_roboflow_dataset(
            api_key=args.api_key,
            workspace=args.workspace,
            project=args.project,
            version=args.version,
            output_dir=args.output_dir,
        )
    print(f"Dataset ready: {data_yaml}")


if __name__ == "__main__":
    main()
