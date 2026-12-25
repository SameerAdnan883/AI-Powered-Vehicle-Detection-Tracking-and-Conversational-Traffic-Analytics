"""Tests for VideoSource abstraction, credential masking, live camera resilience, and DB persistence."""

import cv2
import numpy as np
import pytest

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.engine import TrafficChatbot
from src.config import SceneAnalyticsConfig, Settings
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.video_source import (
    BaseVideoSource,
    IPCameraSource,
    LocalCameraSource,
    probe_live_camera_connection,
    sanitize_stream_url,
)
from src.detection.video_io import VideoMetadata
from src.pipeline import TrafficPipeline


class _FakeVideoCapture:
    """Deterministic OpenCV VideoCapture double for camera reconnection & cleanup tests."""

    def __init__(self, target, frames_sequence, fail_open=False):
        self.target = target
        self._frames = list(frames_sequence)
        self._opened = not fail_open
        self.released = False
        self.idx = 0

    def isOpened(self):
        return self._opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 25.0
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        return 0.0

    def set(self, _prop, _val):
        return True

    def read(self):
        if not self._opened or self.idx >= len(self._frames):
            return False, None
        item = self._frames[self.idx]
        self.idx += 1
        if item is None:
            return False, None
        return True, item

    def release(self):
        self._opened = False
        self.released = True


def test_credential_sanitization_masks_passwords():
    assert (
        sanitize_stream_url("rtsp://admin:SuperSecret123@192.168.1.50:554/h264")
        == "rtsp://***:***@192.168.1.50:554/h264"
    )
    assert sanitize_stream_url("http://192.168.1.50:8080/video") == "http://192.168.1.50:8080/video"


def test_invalid_camera_sources_rejected():
    with pytest.raises(ValueError):
        LocalCameraSource(camera_index=-1)
    with pytest.raises(ValueError):
        IPCameraSource(stream_url="ftp://192.168.1.10/stream")
    with pytest.raises(ValueError):
        IPCameraSource(stream_url="not_a_url")

    ok, msg, frame, _ = probe_live_camera_connection("ip_camera", stream_url="ftp://user:secret@host/live")
    assert ok is False
    assert frame is None
    assert "secret" not in msg


def test_camera_reconnection_and_resource_release(monkeypatch):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    # First capture returns frame 1, then drops (None); second capture (reconnect) returns frame 2 then ends; third fails open
    cap1 = _FakeVideoCapture(0, [blank, None])
    cap2 = _FakeVideoCapture(0, [blank, None])
    cap3 = _FakeVideoCapture(0, [], fail_open=True)
    caps = iter([cap1, cap2, cap3])

    monkeypatch.setattr("src.detection.video_source.cv2.VideoCapture", lambda *_a, **_kw: next(caps))

    src = LocalCameraSource(camera_index=0, reconnect_attempts=1, reconnect_delay_sec=0.0)
    frames = list(src.iter_frames())
    assert len(frames) == 2  # Recovered frame 2 via reconnect!
    src.release()
    assert cap3.released is True


def test_live_pipeline_stop_interrupt_and_chatbot_persistence(tmp_path, monkeypatch):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    # Create an IPCameraSource backed by fake capture with 5 frames + masked credentials
    cap = _FakeVideoCapture(
        "http://camuser:topsecret@10.0.0.5:8080/video",
        [blank, blank, blank, blank, blank],
    )
    monkeypatch.setattr("src.detection.video_source.cv2.VideoCapture", lambda *_a, **_kw: cap)

    src = IPCameraSource(
        stream_url="http://camuser:topsecret@10.0.0.5:8080/video",
        reconnect_attempts=0,
    )
    assert "topsecret" not in src.safe_source_label

    db_url = f"sqlite:///{tmp_path / 'live_test.db'}"
    settings = Settings(database_url=db_url, detector_device="cpu")
    db = DatabaseManager(db_url)
    pipeline = TrafficPipeline(settings=settings, db_manager=db)
    cfg = SceneAnalyticsConfig(counting_direction="a_to_b")

    # Stop cleanly after 3 frames
    stop_counter = {"n": 0}

    def _stop_after_three() -> bool:
        stop_counter["n"] += 1
        return stop_counter["n"] > 3

    res = pipeline.process_source(
        source=src,
        session_name="live_ip_test",
        scene_config=cfg,
        output_video_path=tmp_path / "live_out.mp4",
        snapshot_dir=None,
        stop_check=_stop_after_three,
    )

    assert res.status == "stopped"
    assert res.analytics["processed_frames"] == 3
    assert res.analytics["source_type"] == "ip_camera"
    assert res.analytics["selected_direction"] == "a_to_b"
    assert "topsecret" not in res.analytics["video_path"]
    assert cap.released is True

    # Chatbot queries live session purely from SQLite without touching camera
    bot = TrafficChatbot(TrafficAnalyticsService(db), TrafficRepository(db), settings=settings)
    reply = bot.ask("What is the total number of vehicles detected?", session_id=res.session_id, use_llm=False)
    assert reply.grounded is True
    assert "0" in reply.answer or str(res.analytics["total_vehicles_detected"]) in reply.answer
    db.dispose()


def test_live_stream_interruption_marks_interrupted(tmp_path):
    class _DroppingSource(BaseVideoSource):
        source_type = "ip_camera"

        def __init__(self):
            self.released = False
            self._meta = VideoMetadata("http://10.0.0.9:8080/video", 640, 480, 25.0, 0)

        @property
        def safe_source_label(self):
            return "http://10.0.0.9:8080/video"

        @property
        def metadata(self):
            return self._meta

        def iter_frames(self):
            yield 1, 0.0, np.zeros((480, 640, 3), dtype=np.uint8)
            yield 2, 0.04, np.zeros((480, 640, 3), dtype=np.uint8)
            # Stream drops prematurely before max_frames=10

        def release(self):
            self.released = True

    db_url = f"sqlite:///{tmp_path / 'drop_test.db'}"
    settings = Settings(database_url=db_url, detector_device="cpu")
    db = DatabaseManager(db_url)
    pipeline = TrafficPipeline(settings=settings, db_manager=db)
    src = _DroppingSource()

    res = pipeline.process_source(
        source=src,
        session_name="drop_cam",
        max_frames=10,
        save_annotated_video=False,
        snapshot_dir=None,
    )
    assert res.status == "interrupted"
    assert res.analytics["processed_frames"] == 2
    assert src.released is True
    db.dispose()


@pytest.mark.local_camera
def test_physical_local_camera_hardware_if_available():
    ok, msg, frame, _ = probe_live_camera_connection("local_camera", camera_index=0)
    if not ok:
        pytest.skip(f"Physical local camera unavailable: {msg}")
    assert frame is not None and frame.ndim == 3


def test_incremental_live_processor_and_stop_exception_finalizes_session(tmp_path):
    """Verify LiveCameraSessionProcessor (device stream) and StopException DB finalization."""
    from streamlit.runtime.scriptrunner_utils.exceptions import StopException
    from src.detection.video_source import BaseVideoSource

    db_url = f"sqlite:///{tmp_path / 'live_incremental.db'}"
    settings = Settings(database_url=db_url, detector_device="cpu")
    db = DatabaseManager(db_url)
    pipeline = TrafficPipeline(settings=settings, db_manager=db)

    # 1) Incremental LiveCameraSessionProcessor for phone/tablet/PC continuous device stream
    proc = pipeline.start_live_session(
        session_name="live_device_camera",
        source_label="device_camera",
        width=320,
        height=240,
        fps=15.0,
        save_annotated_video=False,
        snapshot_dir=None,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for idx in range(1, 4):
        ann, stats = proc.process_frame(frame)
        assert ann.shape == (240, 320, 3)
        assert stats["frame_index"] == idx

    res = proc.finish(status="stopped")
    assert res.status == "stopped"
    assert res.analytics["processed_frames"] == 3

    # 2) Simulated Streamlit StopException during CCTV/RTSP loop marks DB session 'stopped'
    class _LoopSource(BaseVideoSource):
        source_type = "ip_camera"

        def __init__(self):
            self._meta = VideoMetadata("rtsp://10.0.0.5:554/stream1", 320, 240, 20.0, 0)

        @property
        def safe_source_label(self):
            return "rtsp://10.0.0.5:554/stream1"

        @property
        def metadata(self):
            return self._meta

        def iter_frames(self):
            for i in range(1, 6):
                yield i, (i - 1) * 0.05, frame

        def release(self):
            pass

    def _raise_stop(frame_idx, _img, _stats):
        if frame_idx >= 2:
            raise StopException()

    with pytest.raises(StopException):
        pipeline.process_source(
            source=_LoopSource(),
            session_name="live_stop_interrupt",
            save_annotated_video=False,
            snapshot_dir=None,
            frame_callback=_raise_stop,
        )

    repo = TrafficRepository(db)
    sessions = repo.list_sessions()
    stopped_sess = next(s for s in sessions if s.session_name == "live_stop_interrupt")
    assert stopped_sess.status == "stopped"
    assert stopped_sess.processed_frames == 2
    db.dispose()


def test_rtsp_cctv_capture_sets_tcp_and_buffer(monkeypatch):
    """Verify IPCameraSource configures rtsp_transport;tcp and low buffer size for CCTV."""
    import os

    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
    cap = _FakeVideoCapture("rtsp://admin:pw@192.168.1.50:554/cam", [np.zeros((240, 320, 3), dtype=np.uint8)])
    recorded_props = {}

    orig_set = cap.set

    def _rec_set(prop, val):
        recorded_props[prop] = val
        return orig_set(prop, val)

    cap.set = _rec_set
    monkeypatch.setattr("src.detection.video_source.cv2.VideoCapture", lambda *_a, **_kw: cap)

    src = IPCameraSource("rtsp://admin:pw@192.168.1.50:554/cam", reconnect_attempts=0)
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == "rtsp_transport;tcp"
    assert recorded_props.get(cv2.CAP_PROP_BUFFERSIZE) == 1.0
    src.release()


def test_streamlit_live_camera_mode_phone_tab_and_cctv_ui():
    """Verify Browser Camera is removed and Local Camera (Phone/Tab/PC) + CCTV/IP Camera work in Streamlit UI."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_src = Path("app.py").read_text()
    assert "st.camera_input" not in app_src
    assert "Browser Camera" not in app_src

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert not at.exception

    mode_radio = next(r for r in at.sidebar.radio if r.label == "Operating Mode")
    mode_radio.set_value("LIVE CAMERA MODE").run()
    assert not at.exception

    # Only This Device Camera (Phone/Tab/PC) and CCTV/IP Stream options exist (no Browser Camera)
    cam_sel = next(sb for sb in at.sidebar.selectbox if sb.label == "Camera Source Type")
    assert cam_sel.options == [
        "📱 This Device Camera (Phone / Tab / PC)",
        "📹 CCTV / IP Stream (RTSP / HTTP)",
    ]
    assert len(at.get("camera_input")) == 0

    # Default Local Camera stays OFF (standby) until user explicitly clicks Turn On / Start Monitoring
    assert at.session_state["live_use_host_opencv"] is False
    assert at.session_state["live_device_camera_enabled"] is False
    assert len(at.error) == 0

    # Clicking Turn On Camera Preview enables camera; Turn Off Camera releases it again
    turn_on_btn = next(b for b in at.button if b.label == "Turn On Camera Preview")
    turn_on_btn.click().run()
    assert at.session_state["live_device_camera_enabled"] is True
    turn_off_btn = next(b for b in at.button if b.label == "Turn Off Camera")
    turn_off_btn.click().run()
    assert at.session_state["live_device_camera_enabled"] is False

    # Verify live frontend supports Rear/Front switch + continuous pumped frames + explicit stopCamera cleanup
    html_text = Path("src/components/live_camera_stream/frontend/index.html").read_text()
    assert "getUserMedia" in html_text
    assert 'facingMode: { ideal: facing }' in html_text
    assert "environment" in html_text
    assert "schedulePump" in html_text
    assert "stopCamera" in html_text
    assert "aspect-ratio: 16 / 9" in html_text
    assert "lastSentHeight" in html_text

    # Regression check: monitoring processes frames cleanly without unconditional per-frame st.rerun() bounce
    assert app_src.count("proc.process_frame(decoded)") == 1
    app_lines = app_src.splitlines()
    proc_line_idx = next(i for i, ln in enumerate(app_lines) if "proc.process_frame(decoded)" in ln)
    tail_block = app_lines[proc_line_idx : proc_line_idx + 14]
    rerun_lines = [ln for ln in tail_block if "st.rerun()" in ln]
    assert len(rerun_lines) == 1
    # Indented inside `if cap_target > 0 ...` only (not unconditional)
    assert len(rerun_lines[0]) - len(rerun_lines[0].lstrip()) > 32
