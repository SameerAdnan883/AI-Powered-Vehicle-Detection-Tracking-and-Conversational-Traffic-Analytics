"""Tests for interactive multi-zone parking editor, state persistence, and independent ROI monitoring."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.service import TrafficAnalyticsService
from src.components.counting_line_canvas import (
    apply_canvas_event,
    clear_parking_zones,
    delete_parking_zone,
    init_line_state,
    rename_parking_zone,
    sync_video_source_line,
    update_parking_zone_rect,
    zones_to_config_polygons,
)
from src.config import SceneAnalyticsConfig, Settings
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.visualizer import draw_scene_preview
from src.parking.detector import ParkingDetector
from src.pipeline import TrafficPipeline
from src.schemas import BBox, ParkingStatusUpdate, TrackedObject


def _trk(tid: int, frame: int, ts: float, cx: float, cy: float) -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        frame_index=frame,
        timestamp_sec=ts,
        bbox=BBox(cx - 20, cy - 40, cx + 20, cy),
        category="car",
        confidence=0.9,
        history=[(frame, cx, cy)],
    )


def test_canvas_multi_zone_creation_auto_naming_colors_and_bounds():
    state = {}
    init_line_state(state)

    # User creates Zone 1 & Zone 2 via canvas (including reversed corner drag)
    ok1 = apply_canvas_event(
        state,
        {
            "interaction_target": "zone",
            "interaction": "create_zone",
            "parking_zones": [
                {"id": "zone_1", "name": "Zone 1", "x1": 0.40, "y1": 0.80, "x2": 0.10, "y2": 0.50}
            ],
            "selected_zone_id": "zone_1",
            "epoch": state["scene_line_epoch"],
            "event_id": "z1",
        },
    )
    ok2 = apply_canvas_event(
        state,
        {
            "interaction_target": "zone",
            "interaction": "create_zone",
            "parking_zones": state["scene_parking_zones"]
            + [{"id": "zone_2", "name": "Zone 2", "x1": 0.60, "y1": 0.40, "x2": 0.90, "y2": 0.75}],
            "selected_zone_id": "zone_2",
            "epoch": state["scene_line_epoch"],
            "event_id": "z2",
        },
    )
    assert ok1 and ok2
    zones = state["scene_parking_zones"]
    assert len(zones) == 2
    assert [z["name"] for z in zones] == ["Zone 1", "Zone 2"]
    assert zones[0]["x1"] == 0.10 and zones[0]["x2"] == 0.40
    assert zones[0]["y1"] == 0.50 and zones[0]["y2"] == 0.80
    assert zones[0]["color"] != zones[1]["color"]
    assert state["scene_selected_zone_id"] == "zone_2"


def test_zone_resize_move_rename_delete_clear_and_stale_epoch_guard():
    state = {}
    init_line_state(state)

    apply_canvas_event(
        state,
        {
            "interaction_target": "zone",
            "parking_zones": [
                {"id": "zone_1", "name": "Zone 1", "x1": 0.10, "y1": 0.20, "x2": 0.30, "y2": 0.40},
                {"id": "zone_2", "name": "Zone 2", "x1": 0.50, "y1": 0.50, "x2": 0.75, "y2": 0.80},
            ],
            "selected_zone_id": "zone_1",
            "epoch": state["scene_line_epoch"],
            "event_id": "init_z",
        },
    )

    # Resize + Move Zone 1 via state helper (simulating corner/edge resize & drag)
    old_epoch = state["scene_line_epoch"]
    assert update_parking_zone_rect(state, "zone_1", 0.15, 0.25, 0.42, 0.55, bump_epoch=True)
    assert state["scene_line_epoch"] == old_epoch + 1
    z1 = state["scene_parking_zones"][0]
    assert (z1["x1"], z1["y1"], z1["x2"], z1["y2"]) == (0.15, 0.25, 0.42, 0.55)

    # Delayed stale component payload from before epoch bump must be rejected
    assert not apply_canvas_event(
        state,
        {
            "interaction_target": "zone",
            "parking_zones": [],
            "epoch": old_epoch,
            "event_id": "stale_z",
        },
    )
    assert len(state["scene_parking_zones"]) == 2

    # Rename Zone 1 (and avoid duplicate collision with Zone 2)
    assert rename_parking_zone(state, "zone_1", "Zone 2", bump_epoch=True)
    assert state["scene_parking_zones"][0]["name"] == "Zone 2 (2)"
    assert rename_parking_zone(state, "zone_1", "North Curb", bump_epoch=True)
    assert state["scene_parking_zones"][0]["name"] == "North Curb"

    # Delete single zone
    assert delete_parking_zone(state, "zone_1", bump_epoch=True)
    assert [z["id"] for z in state["scene_parking_zones"]] == ["zone_2"]

    # Clear all zones resets counter back to Zone 1
    clear_parking_zones(state, bump_epoch=True)
    assert state["scene_parking_zones"] == []
    assert state["scene_zone_next_num"] == 1


def test_normalized_zone_scaling_across_resolutions():
    zones = [
        {"id": "zone_1", "name": "Zone 1", "x1": 0.10, "y1": 0.50, "x2": 0.40, "y2": 0.90, "color": "#f59e0b"},
        {"id": "zone_2", "name": "Zone 2", "x1": 0.60, "y1": 0.20, "x2": 0.90, "y2": 0.60, "color": "#ec4899"},
    ]
    cfg = SceneAnalyticsConfig(parking_zones=zones_to_config_polygons(zones))

    px_540 = cfg.to_pixel_parking_zones(960, 540)
    px_4k = cfg.to_pixel_parking_zones(2160, 3840)

    assert px_540[0] == ("Zone 1", [(96, 270), (384, 270), (384, 486), (96, 486)])
    assert px_540[1] == ("Zone 2", [(576, 108), (864, 108), (864, 324), (576, 324)])
    assert px_4k[0] == ("Zone 1", [(216, 1920), (864, 1920), (864, 3456), (216, 3456)])
    assert px_4k[1] == ("Zone 2", [(1296, 768), (1944, 768), (1944, 2304), (1296, 2304)])


def test_multi_zone_parking_detector_independent_and_deduplicated(tmp_path):
    zones = [
        ("Zone 1", [(0, 0), (200, 0), (200, 200), (0, 200)]),
        ("Zone 2", [(300, 0), (500, 0), (500, 200), (300, 200)]),
    ]
    pd = ParkingDetector(
        parking_zones=zones,
        stationary_radius_px=10.0,
        temp_stop_sec=1.5,
        parking_threshold_sec=4.0,
    )

    # Track 1 inside Zone 1 (stationary), Track 2 inside Zone 2 (moving)
    pd.update([_trk(1, 1, 0.0, 100, 100), _trk(2, 1, 0.0, 320, 100)], 1, 0.0)
    u5 = pd.update([_trk(1, 2, 5.0, 102, 101), _trk(2, 2, 5.0, 420, 100)], 2, 5.0)
    by_pair = {(u.zone_name, u.track_id): u for u in u5}
    assert by_pair[("Zone 1", 1)].status == "potentially_parked"
    assert by_pair[("Zone 1", 1)].status_changed is True
    assert by_pair[("Zone 2", 2)].status == "moving"

    # Even if Track 1 stays in Zone 1 or jitters within Zone 1 after parking, no duplicate parked event fires
    u_jit = pd.update([_trk(1, 3, 6.0, 150, 150)], 3, 6.0)  # moves > 10px inside Zone 1
    assert any(u.zone_name == "Zone 1" and u.status == "moving" for u in u_jit)
    u_repark = pd.update([_trk(1, 4, 11.0, 150, 150)], 4, 11.0)
    z1_repark = [u for u in u_repark if u.zone_name == "Zone 1"][0]
    assert z1_repark.status == "potentially_parked"
    assert z1_repark.status_changed is False  # duplicate suppressed!

    # Track 1 drives into Zone 2 and parks there independently
    pd.update([_trk(1, 5, 12.0, 400, 100)], 5, 12.0)
    u_z2 = pd.update([_trk(1, 6, 17.0, 401, 101)], 6, 17.0)
    z2_park = [u for u in u_z2 if u.zone_name == "Zone 2"][0]
    assert z2_park.status == "potentially_parked"
    assert z2_park.status_changed is True

    # Verify DB persistence also prevents duplicate potentially_parked rows for same zone + track
    db = DatabaseManager(f"sqlite:///{tmp_path / 'dup_park.db'}")
    repo = TrafficRepository(db)
    sess = repo.create_session("pz", "v.mp4", 640, 480, 25.0, 10, "models/yolo11n.pt", {})
    with repo.batched_writer(sess.id, commit_every=10) as bw:
        bw.write_frame(
            1, 0.0, [], [_trk(1, 1, 0.0, 100, 100)], [],
            [
                ParkingStatusUpdate(1, "car", "Zone 1", "potentially_parked", 4.2, 1, 0.0, 100, 100, True),
                ParkingStatusUpdate(1, "car", "Zone 1", "potentially_parked", 8.0, 1, 0.0, 100, 100, True),
                ParkingStatusUpdate(1, "car", "Zone 2", "potentially_parked", 5.0, 1, 0.0, 400, 100, True),
            ],
            [],
        )
        bw.flush()
    park_rows = [e for e in repo.get_parking_events(sess.id) if e.status == "potentially_parked"]
    assert len(park_rows) == 2
    assert {e.zone_name for e in park_rows} == {"Zone 1", "Zone 2"}
    db.dispose()


def test_visualizer_renders_distinct_colors_per_zone():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    zones_1 = [("Zone 1", [(20, 40), (200, 40), (200, 200), (20, 200)])]
    zones_2 = zones_1 + [("Zone 2", [(320, 40), (540, 40), (540, 200), (320, 200)])]
    out1 = draw_scene_preview(frame, [], parking_zones=zones_1, include_counting_line=False)
    out2 = draw_scene_preview(frame, [], parking_zones=zones_2, include_counting_line=False)
    assert not np.array_equal(out1, out2)


def test_app_persists_multi_zone_parking_across_reruns():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    # Preserve existing slider count assertion (only 3 sliders)
    assert len(at.slider) == 3

    apply_canvas_event(
        at.session_state,
        {
            "interaction_target": "zone",
            "parking_zones": [
                {"id": "zone_1", "name": "Zone 1", "x1": 0.08, "y1": 0.55, "x2": 0.35, "y2": 0.90},
                {"id": "zone_2", "name": "Zone 2", "x1": 0.62, "y1": 0.50, "x2": 0.90, "y2": 0.88},
            ],
            "selected_zone_id": "zone_1",
            "epoch": at.session_state["scene_line_epoch"],
            "event_id": "app_z12",
        },
    )
    at.slider[0].set_value(0.45).run()
    assert not at.exception
    assert len(at.session_state["scene_parking_zones"]) == 2
    assert [z["name"] for z in at.session_state["scene_parking_zones"]] == ["Zone 1", "Zone 2"]

    # Switching video source clears zones cleanly; staying on same source preserves them
    assert not sync_video_source_line(at.session_state, at.session_state["scene_line_source"])
    assert len(at.session_state["scene_parking_zones"]) == 2


def test_expanders_collapsed_by_default_and_footer_credit_present():
    """Verify both new expanders start collapsed, work interactively, and show the footer credit."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    exp_by_label = {e.label: e for e in at.expander}
    assert "PARKING ZONE EDITOR" in exp_by_label
    assert "DETECTOR & TEMPORAL PROCESSING PARAMETERS" in exp_by_label
    assert exp_by_label["PARKING ZONE EDITOR"].proto.expanded is False
    assert exp_by_label["DETECTOR & TEMPORAL PROCESSING PARAMETERS"].proto.expanded is False

    # Controls inside each expander are present and functional while preserving zones
    pz_exp = exp_by_label["PARKING ZONE EDITOR"]
    param_exp = exp_by_label["DETECTOR & TEMPORAL PROCESSING PARAMETERS"]
    assert any(b.label == "Clear All Zones" for b in pz_exp.button)
    assert any(s.label == "Detection Confidence Threshold" for s in param_exp.slider)
    assert any(s.label == "Parking Stationary Duration Threshold (sec)" for s in param_exp.slider)
    assert any(s.label == "Parking Stationary Radius (px)" for s in param_exp.slider)

    # Controls inside parameters expander work and preserve zone state across reruns
    apply_canvas_event(
        at.session_state,
        {
            "interaction_target": "zone",
            "parking_zones": [
                {"id": "zone_1", "name": "Zone 1", "x1": 0.12, "y1": 0.52, "x2": 0.42, "y2": 0.88}
            ],
            "selected_zone_id": "zone_1",
            "epoch": at.session_state["scene_line_epoch"],
            "event_id": "exp_z1",
        },
    )
    conf_slider = next(s for s in param_exp.slider if s.label == "Detection Confidence Threshold")
    conf_slider.set_value(0.60).run()
    assert not at.exception
    assert at.session_state["scene_conf"] == 0.60
    assert len(at.session_state["scene_parking_zones"]) == 1

    # Zone controls inside PARKING ZONE EDITOR work when zones exist
    pz_exp_after = next(e for e in at.expander if e.label == "PARKING ZONE EDITOR")
    clear_btn = next(b for b in pz_exp_after.button if b.label == "Clear All Zones")
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["scene_parking_zones"] == []

    # Developer credit footer rendered cleanly
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Developed by Sameer Adnan" in md_text
    assert "Contact: +91 8197359747" in md_text


def test_pipeline_persists_multiple_parking_zones_to_sqlite(tmp_path):
    sample_vid = Path("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4")
    if not sample_vid.exists():
        pytest.skip("Sample UA-DETRAC MVI_20011.mp4 not downloaded")

    cfg = SceneAnalyticsConfig(
        counting_direction="a_to_b",
        parking_zones=[
            ("Zone 1", [(0.05, 0.55), (0.35, 0.55), (0.35, 0.90), (0.05, 0.90)]),
            ("Zone 2", [(0.60, 0.45), (0.92, 0.45), (0.92, 0.88), (0.60, 0.88)]),
        ],
    )
    db_url = f"sqlite:///{tmp_path / 'multi_zone_pipe.db'}"
    settings = Settings(database_url=db_url, detector_device="cpu")
    db = DatabaseManager(db_url)
    pipe = TrafficPipeline(settings=settings, db_manager=db)
    res = pipe.process_video(
        sample_vid,
        scene_config=cfg,
        output_video_path=tmp_path / "mz_out.mp4",
        snapshot_dir=None,
        max_frames=4,
    )
    saved_cfg = res.analytics["session_config"]
    assert saved_cfg["parking_zones_count"] == 2
    assert [z["name"] for z in saved_cfg["parking_zones_norm"]] == ["Zone 1", "Zone 2"]
    db.dispose()
