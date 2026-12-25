"""Deterministic regression tests for persistent counting-line state and snap-back prevention."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.components.counting_line_canvas import (
    DEFAULT_COUNTING_LINE,
    apply_canvas_event,
    commit_line_state,
    init_line_state,
    move_line_normalized,
    normalized_to_frame_pixels,
    reset_line_state,
    sync_video_source_line,
)
from src.config import SceneAnalyticsConfig, Settings
from src.database.connection import DatabaseManager
from src.pipeline import TrafficPipeline


def test_1_to_5_draw_move_endpoints_rotate_and_preserve():
    state = {}
    init_line_state(state, source_id="vid_a.mp4")
    assert state["scene_line_current"] == DEFAULT_COUNTING_LINE

    # 1. Draw a new line
    changed = apply_canvas_event(
        state,
        {
            "ax": 0.20,
            "ay": 0.70,
            "bx": 0.80,
            "by": 0.30,
            "epoch": 0,
            "event_id": "1000:1",
            "interaction": "draw_new",
        },
    )
    assert changed is True
    assert state["scene_line_current"] == ((0.20, 0.70), (0.80, 0.30))

    # 2. Move entire line
    moved_a, moved_b = move_line_normalized(0.20, 0.70, 0.80, 0.30, dx_norm=0.05, dy_norm=-0.10)
    assert apply_canvas_event(
        state,
        {
            "ax": moved_a[0],
            "ay": moved_a[1],
            "bx": moved_b[0],
            "by": moved_b[1],
            "epoch": 0,
            "event_id": "1000:2",
            "interaction": "move_line",
        },
    )
    assert state["scene_line_current"] == ((0.25, 0.60), (0.85, 0.20))

    # 3. Adjust Point A independently
    assert apply_canvas_event(
        state,
        {
            "ax": 0.15,
            "ay": 0.75,
            "bx": 0.85,
            "by": 0.20,
            "epoch": 0,
            "event_id": "1000:3",
            "interaction": "endpoint_a",
        },
    )
    assert state["scene_line_current"] == ((0.15, 0.75), (0.85, 0.20))

    # 4 & 5. Adjust Point B independently (rotating angle steeply)
    assert apply_canvas_event(
        state,
        {
            "ax": 0.15,
            "ay": 0.75,
            "bx": 0.40,
            "by": 0.15,
            "epoch": 0,
            "event_id": "1000:4",
            "interaction": "endpoint_b",
        },
    )
    assert state["scene_line_current"] == ((0.15, 0.75), (0.40, 0.15))


def test_6_to_10_regression_survives_reruns_and_unrelated_controls():
    """Reproduces the snap-back bug: edit line, change controls & run multiple reruns -> line MUST persist."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Verify single-direction UI exposes only A->B and B->A (no 'both')
    dir_radio = next(r for r in at.radio if r.label == "Active Flow Direction to Count")
    assert len(dir_radio.options) == 2

    # Simulate valid user canvas edit (custom slanted road line)
    custom_line = ((0.18, 0.74), (0.82, 0.34))
    assert apply_canvas_event(
        at.session_state,
        {
            "ax": custom_line[0][0],
            "ay": custom_line[0][1],
            "bx": custom_line[1][0],
            "by": custom_line[1][1],
            "epoch": at.session_state["scene_line_epoch"],
            "event_id": "2000:1",
        },
    )

    # 6. Change detection confidence
    conf_slider = next(s for s in at.slider if s.label == "Detection Confidence Threshold")
    conf_slider.set_value(0.55).run()
    assert at.session_state["scene_line_current"] == custom_line

    # 7. Change parking threshold
    park_slider = next(s for s in at.slider if s.label == "Parking Stationary Duration Threshold (sec)")
    park_slider.set_value(18.5).run()
    assert at.session_state["scene_line_current"] == custom_line

    # 8. Change counting direction
    dir_radio = next(r for r in at.radio if r.label == "Active Flow Direction to Count")
    dir_radio.set_value("b_to_a").run()
    assert at.session_state["scene_line_current"] == custom_line

    # 9 & 10. Repeated Streamlit reruns (simulating tab switches / widget activity)
    assert len(at.tabs) == 4
    for _ in range(5):
        at.run()
        assert not at.exception
        assert at.session_state["scene_line_current"] == custom_line
        assert (at.session_state["scene_line_ax"], at.session_state["scene_line_ay"]) == custom_line[0]
        assert (at.session_state["scene_line_bx"], at.session_state["scene_line_by"]) == custom_line[1]


def test_11_delayed_and_duplicate_component_responses_rejected():
    state = {}
    init_line_state(state, source_id="vid.mp4")

    # User draws line in epoch 0
    assert apply_canvas_event(
        state,
        {"ax": 0.25, "ay": 0.65, "bx": 0.75, "by": 0.45, "epoch": 0, "event_id": "evt-1"},
    )
    # Duplicate replay of evt-1 (e.g., Streamlit returning last component value on rerun) is ignored
    assert (
        apply_canvas_event(
            state,
            {"ax": 0.25, "ay": 0.65, "bx": 0.75, "by": 0.45, "epoch": 0, "event_id": "evt-1"},
        )
        is False
    )

    # User clicks Reset Line -> epoch advances to 1
    reset_line_state(state)
    assert state["scene_line_epoch"] == 1
    assert state["scene_line_current"] == DEFAULT_COUNTING_LINE

    # Delayed/stale response from epoch 0 arrives late -> MUST BE REJECTED!
    assert (
        apply_canvas_event(
            state,
            {"ax": 0.11, "ay": 0.22, "bx": 0.88, "by": 0.77, "epoch": 0, "event_id": "evt-stale"},
        )
        is False
    )
    assert state["scene_line_current"] == DEFAULT_COUNTING_LINE


def test_12_and_13_explicit_reset_and_video_source_switch():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()

    apply_canvas_event(
        at.session_state,
        {
            "ax": 0.30,
            "ay": 0.80,
            "bx": 0.70,
            "by": 0.20,
            "epoch": at.session_state["scene_line_epoch"],
            "event_id": "3000:1",
        },
    )
    # 12. Explicit Reset Line button
    reset_btn = next(b for b in at.button if b.label == "Reset Line")
    reset_btn.click().run()
    assert at.session_state["scene_line_current"] == DEFAULT_COUNTING_LINE

    # 13. Video source switch resets only when switching to a genuinely different video
    state = {}
    init_line_state(state, source_id="video_1.mp4")
    apply_canvas_event(
        state,
        {"ax": 0.20, "ay": 0.40, "bx": 0.80, "by": 0.60, "epoch": 0, "event_id": "v1-e1"},
    )
    # Same video -> preserved
    assert sync_video_source_line(state, "video_1.mp4") is False
    assert state["scene_line_current"] == ((0.20, 0.40), (0.80, 0.60))
    # Different video -> reset to defaults & bump epoch
    assert sync_video_source_line(state, "video_2.mp4") is True
    assert state["scene_line_current"] == DEFAULT_COUNTING_LINE
    assert state["scene_line_epoch"] == 1


def test_14_and_15_normalized_accuracy_and_pipeline_receives_latest_coords(tmp_path):
    # 14. Coordinate accuracy across canvas and video resolutions
    assert normalized_to_frame_pixels(0.32, 0.72, 0.72, 0.42, 1920, 1080) == (
        (614, 778),
        (1382, 454),
    )

    # 15. Commit latest edited coordinates and run actual pipeline
    state = {}
    init_line_state(state, source_id="mvi.mp4")
    apply_canvas_event(
        state,
        {"ax": 0.32, "ay": 0.72, "bx": 0.72, "by": 0.42, "epoch": 0, "event_id": "p-1"},
    )
    committed_a, committed_b = commit_line_state(state)
    assert state["scene_line_committed"] == ((0.32, 0.72), (0.72, 0.42))

    sample_vid = Path("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4")
    if sample_vid.exists():
        db_url = f"sqlite:///{tmp_path / 'persist_pipe.db'}"
        settings = Settings(database_url=db_url, detector_device="cpu")
        db = DatabaseManager(db_url)
        pipe = TrafficPipeline(settings=settings, db_manager=db)
        cfg = SceneAnalyticsConfig(
            counting_line_start=committed_a,
            counting_line_end=committed_b,
            counting_direction="a_to_b",
            detector_confidence=0.40,
        )
        res = pipe.process_video(
            sample_vid,
            scene_config=cfg,
            output_video_path=tmp_path / "out.mp4",
            snapshot_dir=None,
            max_frames=3,
        )
        assert res.analytics["session_config"]["counting_line_norm"] == [[0.32, 0.72], [0.72, 0.42]]
        assert res.analytics["session_config"]["counting_line"] == [[307, 388], [691, 226]]
        db.dispose()
