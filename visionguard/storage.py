"""Supabase and local SQLite persistence for violations, evidence media, and analytics."""

from __future__ import annotations

import json
import logging
import mimetypes
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from visionguard.models import ViolationEvent

logger = logging.getLogger("visionguard.storage")


class LocalRepository:
    """SQLite-backed local storage mirroring the Supabase PostgreSQL schema."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                create table if not exists violations (
                    violation_id text primary key,
                    vehicle_id integer not null,
                    vehicle_type text not null,
                    violation_type text not null,
                    plate_number text default 'UNKNOWN',
                    plate_confidence real default 0.0,
                    lane_id text,
                    source_name text default 'default_camera',
                    source_type text default 'video',
                    confidence real default 0.0,
                    speed_px_per_sec real default 0.0,
                    detected_at text not null,
                    video_timestamp_sec real default 0.0,
                    image_path text,
                    clip_path text,
                    plate_image_path text,
                    image_url text,
                    clip_url text,
                    plate_image_url text,
                    bbox text default '[]',
                    metadata text default '{}',
                    review_status text default 'unverified',
                    synced_to_supabase integer default 0,
                    created_at text not null
                )
                """
            )
            conn.execute(
                """
                create table if not exists traffic_sessions (
                    session_id text primary key,
                    source_name text not null,
                    source_type text not null,
                    started_at text not null,
                    ended_at text,
                    frames_processed integer default 0,
                    total_vehicles integer default 0,
                    total_violations integer default 0,
                    vehicle_counts text default '{}',
                    violation_counts text default '{}',
                    lane_counts text default '{}',
                    avg_fps real default 0.0,
                    metadata text default '{}',
                    synced_to_supabase integer default 0
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for json_col, default in (("bbox", []), ("metadata", {})):
            try:
                d[json_col] = json.loads(d.get(json_col) or json.dumps(default))
            except Exception:
                d[json_col] = default
        return d

    def upsert_violation(
        self, event: ViolationEvent | dict[str, Any], synced_to_supabase: bool = False
    ) -> None:
        payload = event.to_dict() if isinstance(event, ViolationEvent) else dict(event)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                insert into violations (
                    violation_id, vehicle_id, vehicle_type, violation_type,
                    plate_number, plate_confidence, lane_id, source_name, source_type,
                    confidence, speed_px_per_sec, detected_at, video_timestamp_sec,
                    image_path, clip_path, plate_image_path,
                    image_url, clip_url, plate_image_url,
                    bbox, metadata, review_status, synced_to_supabase, created_at
                ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(violation_id) do update set
                    plate_number=excluded.plate_number,
                    plate_confidence=excluded.plate_confidence,
                    image_url=coalesce(excluded.image_url, violations.image_url),
                    clip_url=coalesce(excluded.clip_url, violations.clip_url),
                    plate_image_url=coalesce(excluded.plate_image_url, violations.plate_image_url),
                    metadata=excluded.metadata,
                    review_status=excluded.review_status,
                    synced_to_supabase=excluded.synced_to_supabase
                """,
                (
                    payload["violation_id"],
                    int(payload["vehicle_id"]),
                    payload["vehicle_type"],
                    payload["violation_type"],
                    payload.get("plate_number", "UNKNOWN"),
                    float(payload.get("plate_confidence", 0.0)),
                    payload.get("lane_id"),
                    payload.get("source_name", "default_camera"),
                    payload.get("source_type", "video"),
                    float(payload.get("confidence", 0.0)),
                    float(payload.get("speed_px_per_sec", 0.0)),
                    payload.get("detected_at", now_iso),
                    float(payload.get("video_timestamp_sec", 0.0)),
                    payload.get("image_path"),
                    payload.get("clip_path"),
                    payload.get("plate_image_path"),
                    payload.get("image_url"),
                    payload.get("clip_url"),
                    payload.get("plate_image_url"),
                    json.dumps(payload.get("bbox", [])),
                    json.dumps(payload.get("metadata", {})),
                    payload.get("review_status", "unverified"),
                    1 if synced_to_supabase else 0,
                    now_iso,
                ),
            )
            conn.commit()

    def list_violations(
        self,
        violation_type: str | None = None,
        vehicle_type: str | None = None,
        plate_query: str | None = None,
        source_name: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if violation_type and violation_type != "all":
            clauses.append("violation_type = ?")
            params.append(violation_type)
        if vehicle_type and vehicle_type != "all":
            clauses.append("vehicle_type = ?")
            params.append(vehicle_type)
        if source_name and source_name != "all":
            clauses.append("source_name = ?")
            params.append(source_name)
        if plate_query:
            clauses.append("upper(plate_number) like ?")
            params.append(f"%{plate_query.strip().upper()}%")

        where_sql = f"where {' and '.join(clauses)}" if clauses else ""
        sql = f"select * from violations {where_sql} order by detected_at desc limit ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_unsynced_violations(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "select * from violations where synced_to_supabase = 0 order by detected_at asc"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def update_review_status(self, violation_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "update violations set review_status = ? where violation_id = ?",
                (status, violation_id),
            )
            conn.commit()

    def delete_violation(self, violation_id: str) -> None:
        with self._connect() as conn:
            conn.execute("delete from violations where violation_id = ?", (violation_id,))
            conn.commit()

    def upsert_traffic_session(
        self, session: dict[str, Any], synced_to_supabase: bool = False
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                insert into traffic_sessions (
                    session_id, source_name, source_type, started_at, ended_at,
                    frames_processed, total_vehicles, total_violations,
                    vehicle_counts, violation_counts, lane_counts, avg_fps, metadata, synced_to_supabase
                ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(session_id) do update set
                    ended_at=excluded.ended_at,
                    frames_processed=excluded.frames_processed,
                    total_vehicles=excluded.total_vehicles,
                    total_violations=excluded.total_violations,
                    vehicle_counts=excluded.vehicle_counts,
                    violation_counts=excluded.violation_counts,
                    lane_counts=excluded.lane_counts,
                    avg_fps=excluded.avg_fps,
                    metadata=excluded.metadata,
                    synced_to_supabase=excluded.synced_to_supabase
                """,
                (
                    session["session_id"],
                    session["source_name"],
                    session["source_type"],
                    session["started_at"],
                    session.get("ended_at"),
                    int(session.get("frames_processed", 0)),
                    int(session.get("total_vehicles", 0)),
                    int(session.get("total_violations", 0)),
                    json.dumps(session.get("vehicle_counts", {})),
                    json.dumps(session.get("violation_counts", {})),
                    json.dumps(session.get("lane_counts", {})),
                    float(session.get("avg_fps", 0.0)),
                    json.dumps(session.get("metadata", {})),
                    1 if synced_to_supabase else 0,
                ),
            )
            conn.commit()

    def list_traffic_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "select * from traffic_sessions order by started_at desc limit ?",
                (int(limit),),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            for col in ("vehicle_counts", "violation_counts", "lane_counts", "metadata"):
                try:
                    d[col] = json.loads(d.get(col) or "{}")
                except Exception:
                    d[col] = {}
            results.append(d)
        return results


class SupabaseRepository:
    """Supabase PostgreSQL + Storage client for VisionGuard."""

    def __init__(
        self,
        url: str,
        key: str,
        bucket: str = "violation-evidence",
        client: Any = None,
    ) -> None:
        self.url = url
        self.key = key
        self.bucket = bucket
        if client is not None:
            self.client = client
        else:
            import httpx
            from supabase import create_client
            from supabase.client import ClientOptions

            options = ClientOptions(
                postgrest_client_timeout=6,
                postgrest_client_retry=False,
                storage_client_timeout=10,
                httpx_client=httpx.Client(timeout=6.0),
            )
            self.client = create_client(url, key, options=options)

    def test_connection(self) -> tuple[bool, str]:
        """Verify PostgreSQL table and Storage bucket accessibility."""
        try:
            self.client.table("violations").select("violation_id").limit(1).execute()
            buckets = self.client.storage.list_buckets()
            bucket_names = [
                getattr(b, "name", None) or (b.get("name") if isinstance(b, dict) else None)
                for b in (buckets or [])
            ]
            if self.bucket not in bucket_names:
                # Anon keys often cannot list all buckets globally, so verify direct bucket access
                self.client.storage.from_(self.bucket).list()
            return True, f"Connected to Supabase (table 'violations' & bucket '{self.bucket}' ready)."
        except Exception as exc:
            return False, f"Supabase connection error: {exc}"

    def upload_file(self, local_path: str | Path | None, remote_path: str) -> str | None:
        """Upload a local image or video clip to Supabase Storage and return its public URL."""
        if not local_path:
            return None
        path = Path(local_path)
        if not path.exists():
            return None

        mime, _ = mimetypes.guess_type(str(path))
        content_type = mime or "application/octet-stream"
        data = path.read_bytes()

        storage_bucket = self.client.storage.from_(self.bucket)
        storage_bucket.upload(
            path=remote_path,
            file=data,
            file_options={"content-type": content_type, "upsert": "true"},
        )
        public_res = storage_bucket.get_public_url(remote_path)
        if isinstance(public_res, dict):
            return public_res.get("publicUrl") or public_res.get("public_url")
        return str(public_res)

    def upsert_violation(self, event: ViolationEvent | dict[str, Any]) -> dict[str, Any]:
        """Upload violation media assets and insert/upsert the record into Supabase."""
        payload = event.to_dict() if isinstance(event, ViolationEvent) else dict(event)
        vid = payload["violation_id"]

        if payload.get("image_path") and not payload.get("image_url"):
            payload["image_url"] = self.upload_file(
                payload["image_path"], f"images/{vid}.jpg"
            )
        if payload.get("clip_path") and not payload.get("clip_url"):
            payload["clip_url"] = self.upload_file(
                payload["clip_path"], f"clips/{vid}.mp4"
            )
        if payload.get("plate_image_path") and not payload.get("plate_image_url"):
            payload["plate_image_url"] = self.upload_file(
                payload["plate_image_path"], f"plates/{vid}_plate.jpg"
            )

        db_row = {
            "violation_id": payload["violation_id"],
            "vehicle_id": int(payload["vehicle_id"]),
            "vehicle_type": payload["vehicle_type"],
            "violation_type": payload["violation_type"],
            "plate_number": payload.get("plate_number", "UNKNOWN"),
            "plate_confidence": float(payload.get("plate_confidence", 0.0)),
            "lane_id": payload.get("lane_id"),
            "source_name": payload.get("source_name", "default_camera"),
            "source_type": payload.get("source_type", "video"),
            "confidence": float(payload.get("confidence", 0.0)),
            "speed_px_per_sec": float(payload.get("speed_px_per_sec", 0.0)),
            "detected_at": payload["detected_at"],
            "video_timestamp_sec": float(payload.get("video_timestamp_sec", 0.0)),
            "image_path": payload.get("image_path"),
            "clip_path": payload.get("clip_path"),
            "plate_image_path": payload.get("plate_image_path"),
            "image_url": payload.get("image_url"),
            "clip_url": payload.get("clip_url"),
            "plate_image_url": payload.get("plate_image_url"),
            "bbox": payload.get("bbox", []),
            "metadata": payload.get("metadata", {}),
            "review_status": payload.get("review_status", "unverified"),
        }
        self.client.table("violations").upsert(
            db_row, on_conflict="violation_id"
        ).execute()
        return db_row

    def list_violations(
        self,
        violation_type: str | None = None,
        vehicle_type: str | None = None,
        plate_query: str | None = None,
        source_name: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        query = (
            self.client.table("violations")
            .select("*")
            .order("detected_at", desc=True)
            .limit(limit)
        )
        if violation_type and violation_type != "all":
            query = query.eq("violation_type", violation_type)
        if vehicle_type and vehicle_type != "all":
            query = query.eq("vehicle_type", vehicle_type)
        if source_name and source_name != "all":
            query = query.eq("source_name", source_name)
        if plate_query:
            query = query.ilike("plate_number", f"%{plate_query.strip()}%")
        resp = query.execute()
        return list(resp.data or [])

    def update_review_status(self, violation_id: str, status: str) -> None:
        (
            self.client.table("violations")
            .update({"review_status": status})
            .eq("violation_id", violation_id)
            .execute()
        )

    def delete_violation(self, violation_id: str) -> None:
        (
            self.client.table("violations")
            .delete()
            .eq("violation_id", violation_id)
            .execute()
        )

    def upsert_traffic_session(self, session: dict[str, Any]) -> None:
        self.client.table("traffic_sessions").upsert(
            session, on_conflict="session_id"
        ).execute()

    def list_traffic_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        resp = (
            self.client.table("traffic_sessions")
            .select("*")
            .order("started_at", desc=True)
            .limit(limit)
            .execute()
        )
        return list(resp.data or [])


class StorageManager:
    """Unified persistence layer: writes locally and syncs to Supabase when configured."""

    def __init__(
        self,
        local_repo: LocalRepository,
        supabase_repo: SupabaseRepository | None = None,
    ) -> None:
        self.local = local_repo
        self.supabase = supabase_repo
        self._deleted_ids: set[str] = set()

    @property
    def is_supabase_enabled(self) -> bool:
        return self.supabase is not None

    def save_violation(self, event: ViolationEvent) -> dict[str, Any]:
        """Persist violation locally and push to Supabase if available."""
        self.local.upsert_violation(event, synced_to_supabase=False)
        payload = event.to_dict()
        if self.supabase is not None:
            try:
                synced_row = self.supabase.upsert_violation(payload)
                event.image_url = synced_row.get("image_url")
                event.clip_url = synced_row.get("clip_url")
                event.plate_image_url = synced_row.get("plate_image_url")
                self.local.upsert_violation(event, synced_to_supabase=True)
                payload = event.to_dict()
            except Exception as exc:
                logger.warning("Supabase upload failed (kept locally): %s", exc)
        return payload

    def sync_pending_to_supabase(self) -> tuple[int, list[str]]:
        """Upload any unsynced local violation records to Supabase."""
        if self.supabase is None:
            return 0, ["Supabase is not configured."]
        unsynced = self.local.list_unsynced_violations()
        synced_count = 0
        errors: list[str] = []
        for row in unsynced:
            try:
                synced_row = self.supabase.upsert_violation(row)
                self.local.upsert_violation(synced_row, synced_to_supabase=True)
                synced_count += 1
            except Exception as exc:
                errors.append(f"{row.get('violation_id')}: {exc}")
        return synced_count, errors

    def list_violations(
        self,
        violation_type: str | None = None,
        vehicle_type: str | None = None,
        plate_query: str | None = None,
        source_name: str | None = None,
        limit: int = 500,
        prefer_remote: bool = True,
    ) -> list[dict[str, Any]]:
        if prefer_remote and self.supabase is not None:
            try:
                remote = self.supabase.list_violations(
                    violation_type=violation_type,
                    vehicle_type=vehicle_type,
                    plate_query=plate_query,
                    source_name=source_name,
                    limit=limit,
                )
                if remote is not None:
                    filtered = [
                        r for r in remote if r.get("violation_id") not in self._deleted_ids
                    ]
                    if filtered:
                        return filtered
            except Exception as exc:
                logger.warning("Falling back to local SQLite query: %s", exc)
        return self.local.list_violations(
            violation_type=violation_type,
            vehicle_type=vehicle_type,
            plate_query=plate_query,
            source_name=source_name,
            limit=limit,
        )

    def update_review_status(self, violation_id: str, status: str) -> None:
        self.local.update_review_status(violation_id, status)
        if self.supabase is not None:
            try:
                self.supabase.update_review_status(violation_id, status)
            except Exception as exc:
                logger.warning("Supabase review update failed: %s", exc)

    def delete_violation(self, violation_id: str) -> None:
        self._deleted_ids.add(violation_id)
        self.local.delete_violation(violation_id)
        if self.supabase is not None:
            try:
                self.supabase.delete_violation(violation_id)
            except Exception as exc:
                logger.warning("Supabase delete failed: %s", exc)

    def save_traffic_session(self, session: dict[str, Any]) -> None:
        synced = False
        if self.supabase is not None:
            try:
                self.supabase.upsert_traffic_session(session)
                synced = True
            except Exception as exc:
                logger.warning("Supabase session upsert failed: %s", exc)
        self.local.upsert_traffic_session(session, synced_to_supabase=synced)

    def list_traffic_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        if self.supabase is not None:
            try:
                remote = self.supabase.list_traffic_sessions(limit=limit)
                if remote:
                    return remote
            except Exception as exc:
                logger.warning("Falling back to local traffic sessions: %s", exc)
        return self.local.list_traffic_sessions(limit=limit)
