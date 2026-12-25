"""Normalized SQLAlchemy ORM models for vehicle detection, tracking, and traffic events."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all database models."""


class VideoSession(Base):
    __tablename__ = "video_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_name: Mapped[str] = mapped_column(String(200), nullable=False)
    video_path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detector_model: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="running")
    config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    vehicles: Mapped[List["VehicleRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    detections: Mapped[List["DetectionRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    tracking_history: Mapped[List["TrackingHistoryRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    counting_events: Mapped[List["CountingEventRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    parking_events: Mapped[List["ParkingEventRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    entry_exit_events: Mapped[List["EntryExitEventRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class VehicleRecord(Base):
    __tablename__ = "vehicles"
    __table_args__ = (
        UniqueConstraint("session_id", "track_id", name="uq_vehicle_session_track"),
        Index("ix_vehicles_session_cat", "session_id", "primary_category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    primary_category: Mapped[str] = mapped_column(String(32), nullable=False)
    first_seen_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    last_seen_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    first_seen_sec: Mapped[float] = mapped_column(Float, nullable=False)
    last_seen_sec: Mapped[float] = mapped_column(Float, nullable=False)
    max_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    session: Mapped["VideoSession"] = relationship(back_populates="vehicles")


class DetectionRecord(Base):
    __tablename__ = "detections"
    __table_args__ = (
        Index("ix_detections_session_frame", "session_id", "frame_index"),
        Index("ix_detections_session_cat", "session_id", "category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False
    )
    vehicle_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("vehicles.id", ondelete="SET NULL"), nullable=True
    )
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)

    session: Mapped["VideoSession"] = relationship(back_populates="detections")


class TrackingHistoryRecord(Base):
    __tablename__ = "tracking_history"
    __table_args__ = (
        Index("ix_tracking_session_track_frame", "session_id", "track_id", "frame_index"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False
    )
    vehicle_id: Mapped[int] = mapped_column(
        ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_x: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_y: Mapped[float] = mapped_column(Float, nullable=False)
    velocity_x: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    velocity_y: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    session: Mapped["VideoSession"] = relationship(back_populates="tracking_history")


class CountingEventRecord(Base):
    __tablename__ = "counting_events"
    __table_args__ = (
        UniqueConstraint("session_id", "track_id", "line_name", name="uq_counting_once"),
        Index("ix_counting_session_cat", "session_id", "category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False
    )
    vehicle_id: Mapped[int] = mapped_column(
        ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    line_name: Mapped[str] = mapped_column(String(100), nullable=False)
    direction: Mapped[str] = mapped_column(String(32), nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_x: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_y: Mapped[float] = mapped_column(Float, nullable=False)

    session: Mapped["VideoSession"] = relationship(back_populates="counting_events")


class ParkingEventRecord(Base):
    __tablename__ = "parking_events"
    __table_args__ = (
        Index("ix_parking_session_track_frame", "session_id", "track_id", "frame_index"),
        Index("ix_parking_session_status", "session_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False
    )
    vehicle_id: Mapped[int] = mapped_column(
        ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    zone_name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    stationary_duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_x: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_y: Mapped[float] = mapped_column(Float, nullable=False)

    session: Mapped["VideoSession"] = relationship(back_populates="parking_events")


class EntryExitEventRecord(Base):
    __tablename__ = "entry_exit_events"
    __table_args__ = (
        Index("ix_entry_exit_session_type", "session_id", "event_type"),
        Index("ix_entry_exit_session_track", "session_id", "track_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False
    )
    vehicle_id: Mapped[int] = mapped_column(
        ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    zone_name: Mapped[str] = mapped_column(String(100), nullable=False)
    event_type: Mapped[str] = mapped_column(String(16), nullable=False)
    movement_direction: Mapped[str] = mapped_column(String(32), nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_x: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_y: Mapped[float] = mapped_column(Float, nullable=False)

    session: Mapped["VideoSession"] = relationship(back_populates="entry_exit_events")
