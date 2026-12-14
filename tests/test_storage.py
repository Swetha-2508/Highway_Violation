"""Unit tests for SQLite LocalRepository, mocked SupabaseRepository, StorageManager, and dataset zip prep."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

import yaml

from training.download_dataset import extract_dataset_zip
from visionguard.models import ViolationEvent
from visionguard.storage import LocalRepository, StorageManager, SupabaseRepository


class _MockExecResult:
    def __init__(self, data: Any) -> None:
        self.data = data


class _MockTableQuery:
    def __init__(self, store: list[dict[str, Any]], name: str) -> None:
        self._store = store
        self._name = name
        self._op = "select"
        self._payload: Any = None
        self._filters: list[tuple[str, Any]] = []

    def select(self, *_args):
        self._op = "select"
        return self

    def upsert(self, payload, on_conflict=None):
        self._op = "upsert"
        self._payload = payload
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    def delete(self):
        self._op = "delete"
        return self

    def eq(self, col: str, val: Any):
        self._filters.append((col, val))
        return self

    def ilike(self, col: str, pattern: str):
        self._filters.append((col, pattern.strip("%").upper()))
        return self

    def order(self, *_args, **_kwargs):
        return self

    def limit(self, *_args):
        return self

    def execute(self):
        if self._op == "upsert":
            key = "violation_id" if "violation_id" in self._payload else "session_id"
            self._store[:] = [
                r for r in self._store if r.get(key) != self._payload[key]
            ]
            self._store.append(dict(self._payload))
            return _MockExecResult([self._payload])
        if self._op == "update":
            for r in self._store:
                if all(r.get(k) == v for k, v in self._filters):
                    r.update(self._payload)
            return _MockExecResult([])
        if self._op == "delete":
            self._store[:] = [
                r for r in self._store if not all(r.get(k) == v for k, v in self._filters)
            ]
            return _MockExecResult([])
        return _MockExecResult(list(self._store))


class _MockStorageBucket:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def upload(self, path: str, file: bytes, file_options=None):
        self.files[path] = file

    def get_public_url(self, path: str) -> str:
        return f"https://mock.supabase.co/storage/v1/object/public/violation-evidence/{path}"


class _MockStorageRoot:
    def __init__(self) -> None:
        self._bucket = _MockStorageBucket()

    def list_buckets(self):
        return [{"name": "violation-evidence"}]

    def from_(self, _name: str):
        return self._bucket


class _MockSupabaseClient:
    def __init__(self) -> None:
        self.tables: dict[str, list[dict[str, Any]]] = {
            "violations": [],
            "traffic_sessions": [],
        }
        self.storage = _MockStorageRoot()

    def table(self, name: str):
        return _MockTableQuery(self.tables[name], name)


class TestStorageAndDataset(unittest.TestCase):
    def test_local_and_supabase_storage_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img = tmp_path / "snap.jpg"
            img.write_bytes(b"fake-jpg-bytes")
            clip = tmp_path / "clip.mp4"
            clip.write_bytes(b"fake-mp4-bytes")

            local_repo = LocalRepository(tmp_path / "visionguard.db")
            mock_client = _MockSupabaseClient()
            supa_repo = SupabaseRepository(
                url="https://mock.supabase.co",
                key="mock-key",
                client=mock_client,
            )

            ok, msg = supa_repo.test_connection()
            self.assertTrue(ok, msg)

            offline_mgr = StorageManager(local_repo=local_repo, supabase_repo=None)
            ev = ViolationEvent(
                violation_id="VG-TEST-001",
                vehicle_id=4,
                vehicle_type="car",
                violation_type="wrong_way_driving",
                plate_number="MH12AB1234",
                plate_confidence=0.92,
                lane_id="lane_1",
                image_path=str(img),
                clip_path=str(clip),
            )
            offline_mgr.save_violation(ev)
            self.assertEqual(len(local_repo.list_unsynced_violations()), 1)

            online_mgr = StorageManager(local_repo=local_repo, supabase_repo=supa_repo)
            synced, errors = online_mgr.sync_pending_to_supabase()
            self.assertEqual(synced, 1)
            self.assertEqual(errors, [])
            self.assertEqual(len(local_repo.list_unsynced_violations()), 0)
            self.assertEqual(len(mock_client.tables["violations"]), 1)
            self.assertTrue(
                mock_client.tables["violations"][0]["image_url"].endswith(
                    "images/VG-TEST-001.jpg"
                )
            )
            self.assertIn("clips/VG-TEST-001.mp4", mock_client.storage._bucket.files)

    def test_roboflow_zip_extraction_and_yaml_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "roboflow_export.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr(
                    "data.yaml",
                    yaml.safe_dump(
                        {
                            "train": "../train/images",
                            "val": "../valid/images",
                            "nc": 4,
                            "names": ["bus", "car", "motorcycle", "truck"],
                        }
                    ),
                )
                zf.writestr("train/images/sample.jpg", b"img")
                zf.writestr("valid/images/sample.jpg", b"img")

            out_dir = tmp_path / "dataset"
            data_yaml = extract_dataset_zip(zip_path, out_dir)
            loaded = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
            self.assertTrue(Path(loaded["train"]).exists())
            self.assertTrue(Path(loaded["val"]).exists())
            self.assertEqual(loaded["names"], ["bus", "car", "motorcycle", "truck"])


if __name__ == "__main__":
    unittest.main()
