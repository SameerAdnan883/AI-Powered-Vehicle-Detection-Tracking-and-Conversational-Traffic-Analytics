"""Data access layer (CRUD, batch persistence, and read-only SQL helper)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database.connection import DatabaseManager
from src.database.models import (
    CountingEventRecord,
    DetectionRecord,
    EntryExitEventRecord,
    ParkingEventRecord,
    TrackingHistoryRecord,
    VehicleRecord,
    VideoSession,
)
from src.schemas import (
    CountingEvent,
    Detection,
    EntryExitEvent,
    ParkingStatusUpdate,
    TrackedObject,
)


class TrafficRepository:
    """Encapsulates all persistence and retrieval operations for traffic sessions."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def create_session(
        self,
        session_name: str,
        video_path: str,
        width: int,
        height: int,
        fps: float,
        total_frames: int,
        detector_model: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> VideoSession:
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("Video width, height, and fps must be positive")
        with self.db_manager.session_scope() as db:
            session = VideoSession(
                session_name=session_name,
                video_path=video_path,
                width=width,
                height=height,
                fps=fps,
                total_frames=total_frames,
                processed_frames=0,
                detector_model=detector_model,
                status="running",
                config_json=json.dumps(config or {}),
            )
            db.add(session)
            db.flush()
            db.refresh(session)
            return session

    def complete_session(
        self,
        session_id: int,
        processed_frames: int,
        status: str = "completed",
        config_updates: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.db_manager.session_scope() as db:
            session = db.get(VideoSession, session_id)
            if session is None:
                raise ValueError(f"VideoSession {session_id} not found")
            session.processed_frames = processed_frames
            session.status = status
            session.completed_at = datetime.now(timezone.utc)
            if config_updates:
                try:
                    existing_cfg = json.loads(session.config_json or "{}")
                except json.JSONDecodeError:
                    existing_cfg = {}
                existing_cfg.update(config_updates)
                session.config_json = json.dumps(existing_cfg)

    def fail_session(self, session_id: int, processed_frames: int = 0) -> None:
        with self.db_manager.session_scope() as db:
            session = db.get(VideoSession, session_id)
            if session is not None:
                session.processed_frames = processed_frames
                session.status = "failed"
                session.completed_at = datetime.now(timezone.utc)

    def get_session(self, session_id: int) -> Optional[VideoSession]:
        with self.db_manager.session_scope() as db:
            return db.get(VideoSession, session_id)

    def list_sessions(self) -> List[VideoSession]:
        with self.db_manager.session_scope() as db:
            stmt = select(VideoSession).order_by(VideoSession.id.desc())
            return list(db.scalars(stmt).all())

    def delete_session(self, session_id: int) -> bool:
        with self.db_manager.session_scope() as db:
            session = db.get(VideoSession, session_id)
            if session is None:
                return False
            db.delete(session)
            return True

    def persist_frame_batch(
        self,
        session_id: int,
        frame_index: int,
        timestamp_sec: float,
        detections: Sequence[Detection],
        tracks: Sequence[TrackedObject],
        counting_events: Sequence[CountingEvent],
        parking_updates: Sequence[ParkingStatusUpdate],
        entry_exit_events: Sequence[EntryExitEvent],
        vehicle_cache: Dict[int, int],
        persist_all_detections: bool = True,
    ) -> None:
        """Persist one frame's tracked vehicles, detections, and events atomically."""
        with self.db_manager.session_scope() as db:
            self._persist_frame_into_session(
                db=db,
                session_id=session_id,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                detections=detections,
                tracks=tracks,
                counting_events=counting_events,
                parking_updates=parking_updates,
                entry_exit_events=entry_exit_events,
                vehicle_cache=vehicle_cache,
                persist_all_detections=persist_all_detections,
            )

    @contextmanager
    def batched_writer(
        self,
        session_id: int,
        commit_every: int = 30,
        persist_all_detections: bool = True,
    ) -> Iterator["_BatchedFrameWriter"]:
        """Context manager batching SQLite commits every N frames with in-memory ORM caching."""
        with self.db_manager.session_scope() as db:
            writer = _BatchedFrameWriter(
                repository=self,
                db=db,
                session_id=session_id,
                commit_every=max(1, int(commit_every)),
                persist_all_detections=persist_all_detections,
            )
            yield writer

    def _persist_frame_into_session(
        self,
        db: Session,
        session_id: int,
        frame_index: int,
        timestamp_sec: float,
        detections: Sequence[Detection],
        tracks: Sequence[TrackedObject],
        counting_events: Sequence[CountingEvent],
        parking_updates: Sequence[ParkingStatusUpdate],
        entry_exit_events: Sequence[EntryExitEvent],
        vehicle_cache: Dict[int, int],
        persist_all_detections: bool = True,
        orm_vehicle_cache: Optional[Dict[int, VehicleRecord]] = None,
        counted_pairs_cache: Optional[Set[Tuple[int, str]]] = None,
        parked_pairs_cache: Optional[Set[Tuple[int, str]]] = None,
    ) -> None:
        """Write one frame's records into an open SQLAlchemy Session."""
        # 1. Upsert tracked vehicles
        for tr in tracks:
            v_obj = orm_vehicle_cache.get(tr.track_id) if orm_vehicle_cache is not None else None
            if tr.track_id not in vehicle_cache:
                existing = db.scalar(
                    select(VehicleRecord).where(
                        VehicleRecord.session_id == session_id,
                        VehicleRecord.track_id == tr.track_id,
                    )
                )
                if existing is None:
                    v = VehicleRecord(
                        session_id=session_id,
                        track_id=tr.track_id,
                        primary_category=tr.category,
                        first_seen_frame=frame_index,
                        last_seen_frame=frame_index,
                        first_seen_sec=timestamp_sec,
                        last_seen_sec=timestamp_sec,
                        max_confidence=tr.confidence,
                    )
                    db.add(v)
                    db.flush()
                    vehicle_cache[tr.track_id] = v.id
                    v_obj = v
                else:
                    vehicle_cache[tr.track_id] = existing.id
                    v_obj = existing
                if orm_vehicle_cache is not None:
                    orm_vehicle_cache[tr.track_id] = v_obj

            v_id = vehicle_cache[tr.track_id]
            if v_obj is None:
                v_obj = db.get(VehicleRecord, v_id)
                if v_obj is not None and orm_vehicle_cache is not None:
                    orm_vehicle_cache[tr.track_id] = v_obj
            if v_obj is not None:
                v_obj.primary_category = tr.category
                v_obj.last_seen_frame = frame_index
                v_obj.last_seen_sec = timestamp_sec
                if tr.confidence > v_obj.max_confidence:
                    v_obj.max_confidence = tr.confidence

            ax, ay = tr.bbox.bottom_center
            db.add(
                TrackingHistoryRecord(
                    session_id=session_id,
                    vehicle_id=v_id,
                    track_id=tr.track_id,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    anchor_x=ax,
                    anchor_y=ay,
                    velocity_x=tr.velocity_xy[0],
                    velocity_y=tr.velocity_xy[1],
                )
            )

        # 2. Persist raw detections (linked when matched or standalone)
        if persist_all_detections:
            for det in detections:
                db.add(
                    DetectionRecord(
                        session_id=session_id,
                        vehicle_id=None,
                        track_id=None,
                        frame_index=det.frame_index,
                        timestamp_sec=timestamp_sec,
                        category=det.category,
                        confidence=det.confidence,
                        x1=det.bbox.x1,
                        y1=det.bbox.y1,
                        x2=det.bbox.x2,
                        y2=det.bbox.y2,
                    )
                )

        # 3. Persist counting events (deduplicated)
        for evt in counting_events:
            v_id = vehicle_cache.get(evt.track_id)
            if v_id is None:
                continue
            pair = (evt.track_id, evt.line_name)
            if counted_pairs_cache is not None and pair in counted_pairs_cache:
                continue
            exists = db.scalar(
                select(CountingEventRecord.id).where(
                    CountingEventRecord.session_id == session_id,
                    CountingEventRecord.track_id == evt.track_id,
                    CountingEventRecord.line_name == evt.line_name,
                )
            )
            if exists is None:
                db.add(
                    CountingEventRecord(
                        session_id=session_id,
                        vehicle_id=v_id,
                        track_id=evt.track_id,
                        category=evt.category,
                        line_name=evt.line_name,
                        direction=evt.direction,
                        frame_index=evt.frame_index,
                        timestamp_sec=evt.timestamp_sec,
                        anchor_x=evt.anchor_x,
                        anchor_y=evt.anchor_y,
                    )
                )
            if counted_pairs_cache is not None:
                counted_pairs_cache.add(pair)

        # 4. Persist parking status changes (preventing duplicate 'potentially_parked' per vehicle+zone)
        for p_upd in parking_updates:
            if not p_upd.status_changed:
                continue
            v_id = vehicle_cache.get(p_upd.track_id)
            if v_id is None:
                continue
            if p_upd.status == "potentially_parked":
                p_pair = (p_upd.track_id, p_upd.zone_name)
                if parked_pairs_cache is not None and p_pair in parked_pairs_cache:
                    continue
                exists_parked = db.scalar(
                    select(ParkingEventRecord.id).where(
                        ParkingEventRecord.session_id == session_id,
                        ParkingEventRecord.track_id == p_upd.track_id,
                        ParkingEventRecord.zone_name == p_upd.zone_name,
                        ParkingEventRecord.status == "potentially_parked",
                    )
                )
                if exists_parked is not None:
                    if parked_pairs_cache is not None:
                        parked_pairs_cache.add(p_pair)
                    continue
                if parked_pairs_cache is not None:
                    parked_pairs_cache.add(p_pair)
            db.add(
                ParkingEventRecord(
                    session_id=session_id,
                    vehicle_id=v_id,
                    track_id=p_upd.track_id,
                    category=p_upd.category,
                    zone_name=p_upd.zone_name,
                    status=p_upd.status,
                    stationary_duration_sec=p_upd.stationary_duration_sec,
                    frame_index=p_upd.frame_index,
                    timestamp_sec=p_upd.timestamp_sec,
                    anchor_x=p_upd.anchor_x,
                    anchor_y=p_upd.anchor_y,
                )
            )

        # 5. Persist entry/exit events
        for ee in entry_exit_events:
            v_id = vehicle_cache.get(ee.track_id)
            if v_id is None:
                continue
            db.add(
                EntryExitEventRecord(
                    session_id=session_id,
                    vehicle_id=v_id,
                    track_id=ee.track_id,
                    category=ee.category,
                    zone_name=ee.zone_name,
                    event_type=ee.event_type,
                    movement_direction=ee.movement_direction,
                    frame_index=ee.frame_index,
                    timestamp_sec=ee.timestamp_sec,
                    anchor_x=ee.anchor_x,
                    anchor_y=ee.anchor_y,
                )
            )

    def get_session_vehicles(self, session_id: int) -> List[VehicleRecord]:
        with self.db_manager.session_scope() as db:
            stmt = (
                select(VehicleRecord)
                .where(VehicleRecord.session_id == session_id)
                .order_by(VehicleRecord.track_id.asc())
            )
            return list(db.scalars(stmt).all())

    def get_counting_events(self, session_id: int) -> List[CountingEventRecord]:
        with self.db_manager.session_scope() as db:
            stmt = (
                select(CountingEventRecord)
                .where(CountingEventRecord.session_id == session_id)
                .order_by(CountingEventRecord.frame_index.asc())
            )
            return list(db.scalars(stmt).all())

    def get_parking_events(self, session_id: int) -> List[ParkingEventRecord]:
        with self.db_manager.session_scope() as db:
            stmt = (
                select(ParkingEventRecord)
                .where(ParkingEventRecord.session_id == session_id)
                .order_by(ParkingEventRecord.frame_index.asc())
            )
            return list(db.scalars(stmt).all())

    def get_entry_exit_events(self, session_id: int) -> List[EntryExitEventRecord]:
        with self.db_manager.session_scope() as db:
            stmt = (
                select(EntryExitEventRecord)
                .where(EntryExitEventRecord.session_id == session_id)
                .order_by(EntryExitEventRecord.frame_index.asc())
            )
            return list(db.scalars(stmt).all())

    def execute_readonly_sql(
        self, sql: str, max_rows: int = 100
    ) -> List[Dict[str, Any]]:
        """Execute a validated SELECT query under strict read-only SQLite protections.

        Enforces:
        1. Lexical/regex validation (`validate_readonly_sql`).
        2. SQLite URI `mode=ro` when file-backed.
        3. Connection-level `PRAGMA query_only = ON`.
        4. SQLite C-level `set_authorizer` permitting only SELECT + reads on whitelisted tables.
        """
        from src.chatbot.sql_guard import ALLOWED_TABLES, validate_readonly_sql

        safe_sql = validate_readonly_sql(sql, max_rows=max_rows)
        blocked_funcs = {"load_extension", "fts3_tokenizer", "edit", "writefile", "readfile"}

        def _authorizer(action: int, arg1: Optional[str], arg2: Optional[str], _db_name: Optional[str], _trigger: Optional[str]) -> int:
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                if arg1 and arg1.lower() in ALLOWED_TABLES:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION:
                if arg2 and arg2.lower() in blocked_funcs:
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        url = self.db_manager.database_url
        if url.startswith("sqlite:///") and ":memory:" not in url:
            db_file = Path(url.replace("sqlite:///", "", 1)).resolve()
            conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA query_only = ON;")
                conn.set_authorizer(_authorizer)
                cur = conn.execute(safe_sql)
                rows = cur.fetchmany(max_rows)
                return [dict(row) for row in rows]
            finally:
                conn.set_authorizer(None)
                conn.close()

        # In-memory SQLite fallback (used in unit tests) with same query_only + authorizer
        raw_conn = self.db_manager.engine.raw_connection()
        try:
            raw_conn.execute("PRAGMA query_only = ON;")
            raw_conn.set_authorizer(_authorizer)
            cur = raw_conn.execute(safe_sql)
            keys = [desc[0] for desc in cur.description] if cur.description else []
            return [dict(zip(keys, row)) for row in cur.fetchmany(max_rows)]
        finally:
            try:
                raw_conn.set_authorizer(None)
                raw_conn.execute("PRAGMA query_only = OFF;")
            except Exception:
                pass
            raw_conn.close()


class _BatchedFrameWriter:
    """Buffers frame writes into periodic SQLite transactions while caching active ORM rows."""

    def __init__(
        self,
        repository: TrafficRepository,
        db: Session,
        session_id: int,
        commit_every: int = 30,
        persist_all_detections: bool = True,
    ) -> None:
        self.repository = repository
        self.db = db
        self.session_id = session_id
        self.commit_every = max(1, commit_every)
        self.persist_all_detections = persist_all_detections
        self.vehicle_cache: Dict[int, int] = {}
        self._orm_vehicle_cache: Dict[int, VehicleRecord] = {}
        self._counted_pairs_cache: Set[Tuple[int, str]] = set()
        self._parked_pairs_cache: Set[Tuple[int, str]] = set()
        self._pending_frames = 0

    def write_frame(
        self,
        frame_index: int,
        timestamp_sec: float,
        detections: Sequence[Detection],
        tracks: Sequence[TrackedObject],
        counting_events: Sequence[CountingEvent],
        parking_updates: Sequence[ParkingStatusUpdate],
        entry_exit_events: Sequence[EntryExitEvent],
    ) -> None:
        self.repository._persist_frame_into_session(
            db=self.db,
            session_id=self.session_id,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            detections=detections,
            tracks=tracks,
            counting_events=counting_events,
            parking_updates=parking_updates,
            entry_exit_events=entry_exit_events,
            vehicle_cache=self.vehicle_cache,
            persist_all_detections=self.persist_all_detections,
            orm_vehicle_cache=self._orm_vehicle_cache,
            counted_pairs_cache=self._counted_pairs_cache,
            parked_pairs_cache=self._parked_pairs_cache,
        )
        self._pending_frames += 1
        if self._pending_frames >= self.commit_every:
            self.flush()

    def flush(self) -> None:
        if self._pending_frames > 0:
            self.db.commit()
            self._pending_frames = 0
