"""Regression tests for performance optimizations (batched DB writes, async VideoWriter, visualizer, detector caching)."""

from __future__ import annotations

import numpy as np

from src.analytics.service import TrafficAnalyticsService
from src.config import Settings
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.video_io import VideoReader, VideoWriter
from src.detection.visualizer import draw_tracked_scene
from src.pipeline import TrafficPipeline
from src.schemas import (
    BBox,
    CountingEvent,
    Detection,
    EntryExitEvent,
    ParkingStatusUpdate,
    TrackedObject,
)


def test_batched_writer_matches_per_frame_persistence(tmp_path):
    """Batched SQLite persistence must emit identical analytics and deduplication across multi-frame batches."""
    db_batch = DatabaseManager(f"sqlite:///{tmp_path / 'batch.db'}")
    db_frame = DatabaseManager(f"sqlite:///{tmp_path / 'frame.db'}")
    repo_b = TrafficRepository(db_batch)
    repo_f = TrafficRepository(db_frame)

    s_b = repo_b.create_session("batch", "v.mp4", 960, 540, 25.0, 5, "models/yolo11n.pt", {})
    s_f = repo_f.create_session("frame", "v.mp4", 960, 540, 25.0, 5, "models/yolo11n.pt", {})
    frame_cache = {}

    frames_payload = [
        (
            1,
            0.04,
            [Detection(1, BBox(10, 10, 50, 50), "car", 0.70, 2, "car")],
            [TrackedObject(1, 1, 0.04, BBox(10, 10, 50, 50), "car", 0.70)],
            [CountingEvent(1, "car", "main", "inbound", 1, 0.04, 30, 50)],
            [],
            [EntryExitEvent(1, "car", "zone", "entry", "southbound", 1, 0.04, 30, 50)],
        ),
        (
            2,
            0.08,
            [Detection(2, BBox(15, 15, 55, 55), "car", 0.92, 2, "car")],
            [TrackedObject(1, 2, 0.08, BBox(15, 15, 55, 55), "car", 0.92)],
            [CountingEvent(1, "car", "main", "inbound", 2, 0.08, 35, 55)],  # duplicate
            [ParkingStatusUpdate(1, "car", "curb", "potentially_parked", 4.5, 2, 0.08, 35, 55, True)],
            [],
        ),
        (
            3,
            0.12,
            [Detection(3, BBox(100, 20, 180, 90), "truck", 0.85, 7, "truck")],
            [TrackedObject(2, 3, 0.12, BBox(100, 20, 180, 90), "truck", 0.85)],
            [],
            [],
            [EntryExitEvent(1, "car", "zone", "exit", "southbound", 3, 0.12, 35, 55)],
        ),
    ]

    with repo_b.batched_writer(session_id=s_b.id, commit_every=2) as bw:
        for f_idx, ts, dets, trks, ce, pu, ee in frames_payload:
            bw.write_frame(f_idx, ts, dets, trks, ce, pu, ee)
            repo_f.persist_frame_batch(s_f.id, f_idx, ts, dets, trks, ce, pu, ee, frame_cache)
        bw.flush()

    repo_b.complete_session(s_b.id, processed_frames=3)
    repo_f.complete_session(s_f.id, processed_frames=3)

    a_b = TrafficAnalyticsService(db_batch).get_session_analytics(s_b.id)
    a_f = TrafficAnalyticsService(db_frame).get_session_analytics(s_f.id)

    for key in (
        "total_vehicles_detected",
        "total_vehicles_passed",
        "cars_passed",
        "trucks_passed",
        "currently_parked_count",
        "total_entries",
        "total_exits",
        "vehicles_currently_inside",
    ):
        assert a_b[key] == a_f[key], f"Mismatch on {key}: {a_b[key]} != {a_f[key]}"

    assert len(repo_b.get_counting_events(s_b.id)) == 1
    assert repo_b.get_session_vehicles(s_b.id)[0].max_confidence == 0.92

    db_batch.dispose()
    db_frame.dispose()


def test_async_video_writer_writes_ordered_playable_mp4(tmp_path):
    """Async VideoWriter writes all queued frames in order and flushes playable MP4."""
    out_path = tmp_path / "async_test.mp4"
    writer = VideoWriter(out_path, fps=30.0, width=160, height=120, async_write=True)
    for i in range(10):
        frame = np.full((120, 160, 3), fill_value=20 + i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.close()

    assert out_path.exists() and out_path.stat().st_size > 0
    with VideoReader(out_path) as reader:
        assert reader.metadata.width == 160
        assert reader.metadata.height == 120
        frames = [f for _, _, f in reader]
        assert len(frames) == 10
        assert int(frames[0].mean()) < int(frames[-1].mean())


def test_visualizer_tight_roi_and_in_place_match_pixel_output():
    """Optimized in-place + tight-ROI rendering produces bit-identical output to copy mode."""
    base = np.full((480, 640, 3), 40, dtype=np.uint8)
    work = base.copy()
    tracks = [
        TrackedObject(
            track_id=1,
            frame_index=5,
            timestamp_sec=0.2,
            bbox=BBox(100, 120, 220, 210),
            category="car",
            confidence=0.88,
            history=[(1, 150.0, 200.0), (5, 160.0, 210.0)],
        )
    ]
    pzones = [("curb", [(20, 200), (240, 200), (240, 440), (20, 440)])]
    mzone = [(40, 40), (600, 40), (600, 440), (40, 440)]
    line = ((30, 300), (600, 300))

    copied = draw_tracked_scene(
        base,
        tracks=tracks,
        counting_line=line,
        parking_zones=pzones,
        monitored_zone=mzone,
        selected_direction="a_to_b",
        in_place=False,
    )
    in_place_out = draw_tracked_scene(
        work,
        tracks=tracks,
        counting_line=line,
        parking_zones=pzones,
        monitored_zone=mzone,
        selected_direction="a_to_b",
        in_place=True,
    )
    assert np.array_equal(copied, in_place_out)


def test_pipeline_reuses_warm_detector_cache(tmp_path):
    """TrafficPipeline shares one warmed VehicleDetector instance across confidence updates."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'cache.db'}",
        detector_model_path="models/yolo11n.pt",
        detector_device="cpu",
    )
    db = DatabaseManager(settings.database_url)
    pipe = TrafficPipeline(settings=settings, db_manager=db)

    d1 = pipe.get_or_create_detector(confidence_threshold=0.30, warmup=True)
    d2 = pipe.get_or_create_detector(confidence_threshold=0.55, warmup=True)
    assert d1 is d2
    assert d2.confidence_threshold == 0.55
    assert d2._warmed_up is True
    db.dispose()
