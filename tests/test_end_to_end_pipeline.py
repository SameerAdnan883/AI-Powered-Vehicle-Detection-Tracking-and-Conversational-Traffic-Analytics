"""End-to-end integration tests running TrafficPipeline on real UA-DETRAC MVI_20011."""

from pathlib import Path

import pytest

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.engine import TrafficChatbot
from src.config import SceneAnalyticsConfig, Settings
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.video_io import VideoReader
from src.pipeline import TrafficPipeline


def test_end_to_end_pipeline_and_chatbot_without_reprocessing(tmp_path):
    sample_video = Path("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4")
    if not sample_video.exists():
        pytest.skip("Sample UA-DETRAC MVI_20011.mp4 not downloaded")

    db_url = f"sqlite:///{tmp_path / 'e2e.db'}"
    settings = Settings(
        database_url=db_url,
        detector_model_path="models/yolo11n.pt",
        detector_device="cpu",
        detector_confidence=0.30,
    )
    db = DatabaseManager(db_url)
    pipeline = TrafficPipeline(settings=settings, db_manager=db)

    out_vid = tmp_path / "annotated.mp4"
    res = pipeline.process_video(
        video_path=sample_video,
        session_name="e2e_mvi_20011",
        output_video_path=out_vid,
        snapshot_dir=tmp_path / "snaps",
        max_frames=30,
    )

    assert res.session_id >= 1
    assert out_vid.exists() and out_vid.stat().st_size > 1000
    assert res.analytics["available"] is True
    assert res.analytics["processed_frames"] == 30
    assert res.analytics["total_vehicles_detected"] > 0

    # Query chatbot purely from DB on a fresh service instance (no video touched)
    fresh_db = DatabaseManager(db_url)
    bot = TrafficChatbot(
        analytics_service=TrafficAnalyticsService(fresh_db),
        repository=TrafficRepository(fresh_db),
        settings=settings,
    )
    reply = bot.ask(
        "What is the total number of vehicles detected?",
        session_id=res.session_id,
        use_llm=False,
    )
    assert str(res.analytics["total_vehicles_detected"]) in reply.answer

    db.dispose()
    fresh_db.dispose()


def test_pipeline_preserves_scene_config_streams_ordered_frames_and_supports_stop(tmp_path):
    sample_video = Path("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4")
    if not sample_video.exists():
        pytest.skip("Sample UA-DETRAC MVI_20011.mp4 not downloaded")

    db_url = f"sqlite:///{tmp_path / 'cfg_stream.db'}"
    settings = Settings(
        database_url=db_url,
        detector_model_path="models/yolo11n.pt",
        detector_device="cpu",
        detector_confidence=0.30,
    )
    db = DatabaseManager(db_url)
    pipeline = TrafficPipeline(settings=settings, db_manager=db)

    custom_cfg = SceneAnalyticsConfig(
        counting_line_start=(0.32, 0.72),
        counting_line_end=(0.72, 0.42),
        counting_direction="a_to_b",
        detector_confidence=0.40,
        parking_threshold_sec=24.5,
    )

    seen_frames = []

    def _on_frame(f_idx, ann_bgr, stats):
        seen_frames.append((f_idx, ann_bgr.shape, stats))

    out_vid = tmp_path / "custom_out.mp4"
    res = pipeline.process_video(
        video_path=sample_video,
        session_name="custom_cfg_run",
        scene_config=custom_cfg,
        output_video_path=out_vid,
        snapshot_dir=None,
        max_frames=12,
        frame_callback=_on_frame,
    )

    # Ordered frames delivered via callback with exact pipeline telemetry
    assert [f for f, _, _ in seen_frames] == list(range(1, 13))
    assert all(shape == (540, 960, 3) for _, shape, _ in seen_frames)
    assert seen_frames[-1][2]["total_frames"] == 12
    assert seen_frames[-1][2]["processing_fps"] > 0

    # Exact configuration persisted in DB session
    saved_cfg = res.analytics["session_config"]
    assert saved_cfg["counting_line"] == [[307, 388], [691, 226]]
    assert saved_cfg["selected_direction"] == "a_to_b"
    assert saved_cfg["detector_confidence"] == 0.40
    assert saved_cfg["parking_threshold_sec"] == 24.5

    # Output MP4 exists and opens cleanly
    with VideoReader(out_vid) as reader:
        assert reader.metadata.width == 960 and reader.metadata.height == 540
        assert reader.metadata.total_frames == 12

    # Clean cancellation mid-stream via stop_check
    stop_after = {"n": 0}

    def _stop():
        stop_after["n"] += 1
        return stop_after["n"] > 4

    res_stopped = pipeline.process_video(
        video_path=sample_video,
        session_name="stopped_run",
        scene_config=custom_cfg,
        output_video_path=tmp_path / "stopped_out.mp4",
        snapshot_dir=None,
        max_frames=20,
        stop_check=_stop,
    )
    assert res_stopped.status == "stopped"
    assert res_stopped.analytics["processed_frames"] == 4
    db.dispose()
