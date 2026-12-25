"""Tests for interactive draggable counting-line canvas, coordinate mapping, and Scene Setup UI."""

import py_compile
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.components.counting_line_canvas import (
    canvas_to_normalized,
    compute_aspect_preserving_size,
    encode_frame_to_jpeg_base64,
    line_canvas_to_normalized,
    move_line_normalized,
    normalized_to_frame_pixels,
)
from src.config import SceneAnalyticsConfig, Settings
from src.counting.line_counter import VirtualLineCounter
from src.database.connection import DatabaseManager
from src.detection.video_source import extract_first_valid_frame
from src.detection.visualizer import draw_scene_preview, draw_tracked_scene
from src.pipeline import TrafficPipeline
from src.schemas import BBox, Detection, TrackedObject


def test_first_frame_extraction_on_real_sample():
    sample_vid = Path("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4")
    if not sample_vid.exists():
        pytest.skip("Sample MVI_20011.mp4 not available")
    meta, frame = extract_first_valid_frame(sample_vid)
    assert meta.width == 960 and meta.height == 540
    assert meta.fps == 25.0
    assert frame.shape == (540, 960, 3)


def test_draw_new_line_and_endpoint_dragging_normalization():
    # 1. Draw a new line on a resized 800x450 canvas
    (ax, ay), (bx, by) = line_canvas_to_normalized(160, 270, 640, 180, canvas_width=800, canvas_height=450)
    assert (ax, ay) == (0.20, 0.60)
    assert (bx, by) == (0.80, 0.40)

    # 2. Drag Point A independently while Point B remains unchanged
    new_ax, new_ay = canvas_to_normalized(240, 315, canvas_width=800, canvas_height=450)
    assert (new_ax, new_ay) == (0.30, 0.70)
    assert (bx, by) == (0.80, 0.40)

    # 3. Drag Point B independently while Point A remains unchanged
    new_bx, new_by = canvas_to_normalized(720, 90, canvas_width=800, canvas_height=450)
    assert (new_ax, new_ay) == (0.30, 0.70)
    assert (new_bx, new_by) == (0.90, 0.20)


def test_move_complete_line_preserves_length_and_angle():
    (ax, ay), (bx, by) = move_line_normalized(0.20, 0.60, 0.80, 0.40, dx_norm=0.10, dy_norm=-0.15)
    assert (ax, ay) == (0.30, 0.45)
    assert (bx, by) == (0.90, 0.25)
    assert round(bx - ax, 4) == 0.60
    assert round(by - ay, 4) == -0.20

    # Clamping against boundary must preserve segment span rather than squashing length
    (c_ax, c_ay), (c_bx, c_by) = move_line_normalized(0.20, 0.60, 0.80, 0.40, dx_norm=0.50, dy_norm=0.0)
    assert round(c_bx - c_ax, 4) == 0.60
    assert c_bx == 1.0


def test_aspect_ratio_preserving_mapping_across_resolutions():
    assert compute_aspect_preserving_size(1920, 1080, max_width=860) == (860, 484)
    assert compute_aspect_preserving_size(960, 540, max_width=860) == (860, 484)
    assert compute_aspect_preserving_size(640, 360, max_width=860) == (640, 360)

    # Normalized coordinates map cleanly to any video resolution
    assert normalized_to_frame_pixels(0.25, 0.50, 0.75, 0.50, 1920, 1080) == ((480, 540), (1440, 540))
    assert normalized_to_frame_pixels(0.25, 0.50, 0.75, 0.50, 960, 540) == ((240, 270), (720, 270))
    assert normalized_to_frame_pixels(0.25, 0.50, 0.75, 0.50, 640, 360) == ((160, 180), (480, 180))


def test_only_one_configured_counting_line_is_drawn(monkeypatch):
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    cfg = SceneAnalyticsConfig(
        counting_line_start=(0.32, 0.72),
        counting_line_end=(0.72, 0.42),
        counting_direction="a_to_b",
    )
    expected_line = cfg.to_pixel_line(960, 540)

    recorded_lines = []
    orig_line = cv2.line

    def _spy_line(img, pt1, pt2, *args, **kwargs):
        recorded_lines.append((tuple(pt1), tuple(pt2)))
        return orig_line(img, pt1, pt2, *args, **kwargs)

    monkeypatch.setattr("src.detection.visualizer.cv2.line", _spy_line)

    # Canvas background mode (include_counting_line=False) draws ZERO static lines on background
    draw_scene_preview(
        frame,
        [Detection(1, BBox(100, 100, 200, 180), "car", 0.85, 2, "car")],
        counting_line=None,
        include_counting_line=False,
    )
    assert recorded_lines == []

    # Tracked video rendering draws ONLY the single configured line
    draw_tracked_scene(
        frame,
        [TrackedObject(1, 1, 0.04, BBox(100, 100, 200, 180), "car", 0.85)],
        counting_line=expected_line,
        selected_direction="a_to_b",
        parking_zones=cfg.to_pixel_parking_zones(960, 540),
        monitored_zone=cfg.to_pixel_monitored_zone(960, 540),
    )
    assert recorded_lines == [expected_line]


def test_preview_direction_arrows_and_canvas_payload():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    dets = [Detection(1, BBox(200, 80, 280, 150), "bus", 0.78, 5, "bus")]
    prev_a2b = draw_scene_preview(frame, dets, ((32, 200), (608, 200)), "a_to_b")
    prev_b2a = draw_scene_preview(frame, dets, ((32, 200), (608, 200)), "b_to_a")
    assert not np.array_equal(prev_a2b, prev_b2a)
    b64 = encode_frame_to_jpeg_base64(frame)
    assert isinstance(b64, str) and len(b64) > 100


def test_actual_counting_uses_configured_custom_line_and_pipeline(tmp_path):
    # Verify VirtualLineCounter uses user-drawn diagonal line strictly
    cfg = SceneAnalyticsConfig(
        counting_line_start=(0.20, 0.70),
        counting_line_end=(0.80, 0.30),
        counting_direction="a_to_b",
    )
    p1, p2 = cfg.to_pixel_line(1000, 1000)  # (200, 700) -> (800, 300)
    counter = VirtualLineCounter("custom", p1, p2, selected_direction=cfg.counting_direction)

    # Track 1 crosses the custom diagonal line around (500, 500)
    counter.update([TrackedObject(1, 1, 0.0, BBox(480, 400, 520, 450), "car", 0.9)])
    evts = counter.update([TrackedObject(1, 2, 0.1, BBox(480, 510, 520, 560), "car", 0.9)])
    assert len(evts) == 1

    # Track 2 moves only on the left outside the segment (x=100) -> not counted
    counter.update([TrackedObject(2, 1, 0.0, BBox(80, 400, 120, 450), "car", 0.9)])
    evts2 = counter.update([TrackedObject(2, 2, 0.1, BBox(80, 600, 120, 650), "car", 0.9)])
    assert evts2 == []
    assert counter.total_count == 1

    # Verify TrafficPipeline persists custom canvas coordinates into SQLite
    sample_vid = Path("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4")
    if sample_vid.exists():
        db_url = f"sqlite:///{tmp_path / 'canvas_pipe.db'}"
        settings = Settings(database_url=db_url, detector_device="cpu")
        db = DatabaseManager(db_url)
        pipe = TrafficPipeline(settings=settings, db_manager=db)
        res = pipe.process_video(
            sample_vid,
            scene_config=cfg,
            output_video_path=tmp_path / "out.mp4",
            snapshot_dir=None,
            max_frames=3,
        )
        assert res.analytics["session_config"]["counting_line_norm"] == [[0.2, 0.7], [0.8, 0.3]]
        db.dispose()


def test_app_has_no_coordinate_sliders_and_persists_custom_line_on_reruns():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    app_src = app_path.read_text(encoding="utf-8")

    # Ensure manual coordinate sliders and heading are completely removed
    for forbidden in (
        "Counting Line Normalized Endpoints",
        "Point A — X",
        "Point A — Y",
        "Point B — X",
        "Point B — Y",
    ):
        assert forbidden not in app_src

    assert (
        Path(__file__).resolve().parent.parent
        / "src/components/counting_line_canvas/frontend/index.html"
    ).is_file()

    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Also verify there are no numeric coordinate sliders (only confidence, park thresh, park radius = 3 sliders)
    assert len(at.slider) == 3

    # Simulate user drawing a custom line (stored in session_state) and changing confidence/direction reruns
    at.session_state["scene_line_current"] = ((0.22, 0.68), (0.78, 0.35))
    at.session_state["scene_line_ax"] = 0.22
    at.session_state["scene_line_ay"] = 0.68
    at.session_state["scene_line_bx"] = 0.78
    at.session_state["scene_line_by"] = 0.35
    dir_radio = next(r for r in at.radio if r.label == "Active Flow Direction to Count")
    dir_radio.set_value("b_to_a").run()
    at.slider[0].set_value(0.55).run()  # Change confidence threshold
    assert at.session_state["scene_line_current"] == ((0.22, 0.68), (0.78, 0.35))
    assert at.session_state["scene_line_ax"] == 0.22
    assert at.session_state["scene_line_ay"] == 0.68
    assert at.session_state["scene_line_bx"] == 0.78
    assert at.session_state["scene_line_by"] == 0.35
    assert at.session_state["scene_direction"] == "b_to_a"
    assert at.session_state["scene_conf"] == 0.55

    # Reset Line button restores default coordinates
    reset_btn = next(b for b in at.button if b.label == "Reset Line")
    reset_btn.click().run()
    assert at.session_state["scene_line_ax"] == 0.05
    assert at.session_state["scene_line_ay"] == 0.58
    assert at.session_state["scene_line_bx"] == 0.95
    assert at.session_state["scene_line_by"] == 0.58
