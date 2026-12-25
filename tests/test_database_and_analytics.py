"""Tests for database schema, persistence, retrieval, and analytics metrics."""

from src.analytics.service import TrafficAnalyticsService
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.schemas import (
    BBox,
    CountingEvent,
    Detection,
    EntryExitEvent,
    ParkingStatusUpdate,
    TrackedObject,
)


def test_database_persistence_and_analytics_metrics(tmp_path):
    db_file = tmp_path / "test_traffic.db"
    db = DatabaseManager(f"sqlite:///{db_file}")
    repo = TrafficRepository(db)
    analytics = TrafficAnalyticsService(db)

    sess = repo.create_session(
        session_name="unit_test_cam",
        video_path="dummy.mp4",
        width=960,
        height=540,
        fps=25.0,
        total_frames=10,
        detector_model="models/yolo11n.pt",
        config={"class_mapping_mode": "coco"},
    )
    cache = {}

    # Frame 1: Track 1 (car) and Track 2 (bus)
    repo.persist_frame_batch(
        session_id=sess.id,
        frame_index=1,
        timestamp_sec=0.04,
        detections=[
            Detection(1, BBox(10, 10, 50, 50), "car", 0.9, 2, "car"),
            Detection(1, BBox(100, 10, 180, 90), "bus", 0.85, 5, "bus"),
        ],
        tracks=[
            TrackedObject(1, 1, 0.04, BBox(10, 10, 50, 50), "car", 0.9),
            TrackedObject(2, 1, 0.04, BBox(100, 10, 180, 90), "bus", 0.85),
        ],
        counting_events=[
            CountingEvent(1, "car", "main", "inbound", 1, 0.04, 30, 50),
        ],
        parking_updates=[
            ParkingStatusUpdate(2, "bus", "curb", "potentially_parked", 5.0, 1, 0.04, 140, 90, status_changed=True),
        ],
        entry_exit_events=[
            EntryExitEvent(1, "car", "zone", "entry", "southbound", 1, 0.04, 30, 50),
            EntryExitEvent(2, "bus", "zone", "entry", "eastbound", 1, 0.04, 140, 90),
        ],
        vehicle_cache=cache,
    )

    # Frame 2: Track 1 exits, Track 3 (car) crosses line (duplicate Track 1 count ignored)
    repo.persist_frame_batch(
        session_id=sess.id,
        frame_index=2,
        timestamp_sec=0.08,
        detections=[Detection(2, BBox(200, 10, 250, 50), "car", 0.92, 2, "car")],
        tracks=[TrackedObject(3, 2, 0.08, BBox(200, 10, 250, 50), "car", 0.92)],
        counting_events=[
            CountingEvent(1, "car", "main", "inbound", 2, 0.08, 30, 50),  # duplicate ignored
            CountingEvent(3, "car", "main", "inbound", 2, 0.08, 225, 50),
        ],
        parking_updates=[],
        entry_exit_events=[
            EntryExitEvent(1, "car", "zone", "exit", "southbound", 2, 0.08, 30, 50),
        ],
        vehicle_cache=cache,
    )
    repo.complete_session(sess.id, processed_frames=2)

    m = analytics.get_session_analytics(sess.id)
    assert m["available"] is True
    assert m["total_vehicles_detected"] == 3
    assert m["total_vehicles_passed"] == 2
    assert m["cars_passed"] == 2
    assert m["buses_passed"] == 0
    assert m["trucks_passed"] == 0
    assert m["currently_parked_count"] == 1
    assert m["total_entries"] == 2
    assert m["total_exits"] == 1
    assert m["vehicles_currently_inside"] == 1
    assert m["entry_exit_difference"] == 1
    assert m["most_frequent_detected_category"] == "car"
    db.dispose()
