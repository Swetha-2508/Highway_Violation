# VisionGuard — Intelligent Highway Traffic Violation & ANPR System

VisionGuard is an end-to-end computer vision traffic monitoring system built with **Python, OpenCV, YOLOv8n, ByteTrack, EasyOCR, Streamlit, and Supabase**.

## Architecture

1. **Input Source Selection**: Live webcam, CCTV / IP camera (`rtsp://` / `http://`), recorded highway video uploads (`.mp4`, `.avi`, `.mov`, `.mkv`), or simulated live highway feed.
2. **Video Processing (OpenCV)**: Frame extraction, resizing, optional CLAHE contrast preprocessing, UTC/video timestamping, and a rolling pre/post-violation frame buffer.
3. **Vehicle Detection (YOLOv8n)**: Fine-tuned on the Roboflow **Vehicles Dataset – Version 1** (Workspace: `sainaik-fkk3k`, License: CC BY 4.0) with automatic fallback to COCO vehicle classes (`car`, `bus`, `truck`, `motorcycle`).
4. **Vehicle Tracking (ByteTrack)**: Persistent vehicle IDs, per-track trajectory history, and velocity estimation.
5. **Lane Detection & Movement Analysis**: Configurable normalized lane polygons, expected traffic flow vectors, solid divider lines, emergency shoulders (`config/lanes_default.json`), plus optional OpenCV HLS + Canny + HoughLinesP road marking detection.
6. **Traffic Violation Detection**:
   - **Wrong-Way Driving** (trajectory displacement vs. expected lane flow cosine similarity)
   - **Solid-Line Crossing** (2D trajectory segment intersection against solid dividers)
   - **Emergency-Lane Misuse** (dwell-time occupancy inside designated emergency shoulder)
7. **ANPR (YOLO + EasyOCR)**: Optional YOLO plate localization + OpenCV morphological fallback, contrast enhancement, and multi-frame plate voting via EasyOCR.
8. **Evidence Generation & Supabase Storage**: Annotated violation snapshot (`.jpg`), license plate crop (`.jpg`), pre/post-violation clip (`.mp4`), synced to Supabase Storage & PostgreSQL (`supabase/schema.sql`) with automatic local SQLite fallback & offline-to-cloud sync.
9. **Streamlit Dashboard (`app.py`)**: Live monitoring, recorded video analysis, traffic analytics, searchable violation history & evidence vault, and system/training settings.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and fill in your Roboflow and Supabase credentials:
```bash
copy .env.example .env
```

### 3. Setup Supabase Schema
Open your Supabase project's **SQL Editor** and execute `supabase/schema.sql`. This creates:
- `public.violations`
- `public.traffic_sessions`
- Storage bucket `violation-evidence` and RLS policies.

### 4. Download Roboflow Vehicles Dataset (v1) & Fine-Tune YOLOv8n
Dataset: https://app.roboflow.com/sainaik-fkk3k/vehicles-qz09z7v5gy/1 (CC BY 4.0)

```bash
python training/download_dataset.py --api-key YOUR_ROBOFLOW_API_KEY
python training/train_yolov8n.py --epochs 50 --imgsz 640 --batch 16
```
Or if you manually downloaded the YOLOv8 zip export from Roboflow:
```bash
python training/download_dataset.py --zip-path path/to/vehicles.v1i.yolov8.zip
python training/train_yolov8n.py --epochs 50 --imgsz 640 --batch 16
```
Trained weights are exported to `models/visionguard_yolov8n.pt`.

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

### 6. Run Automated Tests
```bash
pytest -v
```
