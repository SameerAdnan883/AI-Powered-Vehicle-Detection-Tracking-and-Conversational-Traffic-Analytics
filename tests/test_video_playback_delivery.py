"""Tests for browser-playable MP4 delivery via /app/static/ HTTP Range serving and faststart."""

from pathlib import Path
import struct

import numpy as np
import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest
from streamlit.web.server.starlette.starlette_routes import create_app_static_serving_routes

from src.detection.video_io import (
    VideoReader,
    VideoWriter,
    prepare_web_playable_mp4,
    publish_static_video,
    relocate_moov_faststart,
)


def _list_top_atoms(mp4_path: Path):
    atoms = []
    sz = mp4_path.stat().st_size
    with mp4_path.open("rb") as f:
        pos = 0
        while pos + 8 <= sz:
            f.seek(pos)
            hdr = f.read(8)
            box_sz, box_t = struct.unpack(">I4s", hdr)
            if box_sz == 1:
                box_sz = struct.unpack(">Q", f.read(8))[0]
            elif box_sz == 0:
                box_sz = sz - pos
            atoms.append((box_t.decode("latin1", "replace"), pos, box_sz))
            pos += box_sz
    return atoms


def test_relocate_moov_faststart_places_moov_before_mdat_and_preserves_frames(tmp_path):
    """Pure-Python faststart relocates moov before mdat and preserves exact frames & duration."""
    src_mp4 = tmp_path / "raw_cv.mp4"
    writer = VideoWriter(src_mp4, fps=25.0, width=160, height=120)
    expected_means = []
    for i in range(15):
        frame = np.full((120, 160, 3), fill_value=20 + i * 12, dtype=np.uint8)
        expected_means.append(float(frame.mean()))
        writer.write(frame)
    writer.close()

    fast_mp4 = tmp_path / "faststart.mp4"
    out = relocate_moov_faststart(src_mp4, fast_mp4)
    assert out == fast_mp4 and fast_mp4.exists()

    atoms = _list_top_atoms(fast_mp4)
    types = [t for t, _, _ in atoms]
    assert "moov" in types and "mdat" in types
    assert types.index("moov") < types.index("mdat"), f"Expected moov before mdat, got {atoms}"

    with VideoReader(fast_mp4) as vr:
        assert vr.metadata.width == 160
        assert vr.metadata.height == 120
        assert vr.metadata.fps == pytest.approx(25.0, rel=1e-2)
        frames = [f for _, _, f in vr]
        assert len(frames) == 15
        assert [float(f.mean()) for f in frames] == pytest.approx(expected_means, abs=6.0)

    leftover_tmps = [p.name for p in tmp_path.iterdir() if p.name.startswith(".faststart")]
    assert leftover_tmps == []


def test_relocate_moov_faststart_on_real_annotated_mp4(tmp_path):
    """Verify faststart atom relocation works on actual pipeline-generated annotated MP4."""
    real_mp4 = Path("outputs/session_15_MVI_20011_annotated.mp4")
    if not real_mp4.exists():
        pytest.skip("Sample annotated MP4 not present")

    out_mp4 = tmp_path / "session_15_web.mp4"
    relocate_moov_faststart(real_mp4, out_mp4)

    atoms = _list_top_atoms(out_mp4)
    types = [t for t, _, _ in atoms]
    assert types.index("moov") < types.index("mdat")

    with VideoReader(real_mp4) as vr_orig, VideoReader(out_mp4) as vr_fast:
        assert vr_fast.metadata.width == vr_orig.metadata.width
        assert vr_fast.metadata.height == vr_orig.metadata.height
        assert vr_fast.metadata.fps == pytest.approx(vr_orig.metadata.fps, rel=1e-2)
        assert vr_fast.metadata.total_frames == vr_orig.metadata.total_frames


def test_prepare_web_playable_mp4_hardened_ffmpeg_and_fallback(tmp_path, monkeypatch):
    """Verify Cloud-hardened ffmpeg libx264 flags and fallback to relocate_moov_faststart."""
    src_mp4 = tmp_path / "sample.mp4"
    w = VideoWriter(src_mp4, fps=30.0, width=160, height=120)
    for _ in range(5):
        w.write(np.zeros((120, 160, 3), dtype=np.uint8))
    w.close()

    called_cmds = []

    class _FakeProc:
        returncode = 0
        stderr = ""

    def _fake_run(cmd, **_kwargs):
        called_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(src_mp4.read_bytes())
        return _FakeProc()

    monkeypatch.setattr(
        "src.detection.video_io.shutil.which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )
    monkeypatch.setattr("src.detection.video_io.subprocess.run", _fake_run)

    dst_mp4 = tmp_path / "sample_web.mp4"
    res = prepare_web_playable_mp4(src_mp4, dst_mp4)
    assert res == dst_mp4 and dst_mp4.exists()
    assert len(called_cmds) == 1
    cmd = called_cmds[0]
    assert cmd[cmd.index("-threads") + 1] == "2"
    assert cmd[cmd.index("-c:v") + 1] == "libx264"
    assert cmd[cmd.index("-tune") + 1] == "fastdecode"
    assert cmd[cmd.index("-profile:v") + 1] == "main"
    assert cmd[cmd.index("-crf") + 1] == "24"
    assert cmd[cmd.index("-maxrate") + 1] == "3500k"
    assert cmd[cmd.index("-bufsize") + 1] == "7000k"
    assert cmd[cmd.index("-g") + 1] == "30"
    assert cmd[cmd.index("-movflags") + 1] == "+faststart"
    assert "yuv420p" in cmd
    assert "-level" not in cmd  # Allows 4K portrait/landscape resolutions cleanly

    class _FailProc:
        returncode = 1
        stderr = "mock ffmpeg error"

    monkeypatch.setattr("src.detection.video_io.subprocess.run", lambda *a, **k: _FailProc())
    dst_fb = tmp_path / "fallback_web.mp4"
    prepare_web_playable_mp4(src_mp4, dst_fb)
    types = [t for t, _, _ in _list_top_atoms(dst_fb)]
    assert types.index("moov") < types.index("mdat")
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_publish_static_video_tokens_pruning_and_size_fallback(tmp_path):
    """Verify unpredictable tokens, concurrent-session protection, expired cleanup, and ceiling fallback."""
    import os
    import time

    src_mp4 = tmp_path / "processed.mp4"
    w = VideoWriter(src_mp4, fps=25.0, width=160, height=120)
    for _ in range(6):
        w.write(np.full((120, 160, 3), 100, dtype=np.uint8))
    w.close()

    static_dir = tmp_path / "static"
    static_dir.mkdir()

    # 1) Fresh active .part file (e.g., concurrent ffmpeg run) and fresh replay files must NOT be deleted
    active_part = static_dir / ".replay_concurrent_999.part"
    active_part.write_bytes(b"transcoding-in-progress")

    published_paths = []
    for _ in range(4):
        disk_path, static_url = publish_static_video(src_mp4, static_dir, max_keep=2)
        assert disk_path is not None and disk_path.exists()
        assert static_url == f"/app/static/{disk_path.name}"
        assert disk_path.name.startswith("replay_") and disk_path.name.endswith(".mp4")
        published_paths.append(disk_path)

    assert len({p.name for p in published_paths}) == 4
    assert active_part.exists(), "Concurrent in-progress .part file must never be deleted prematurely"
    assert all(p.exists() for p in published_paths), "Recently active session replays must not be pruned prematurely"

    # 2) Mark older temps & replays expired (>30 min old), pin published_paths[0] as actively viewed
    old_ts = time.time() - 3600.0
    expired_tmp = static_dir / "old_interrupted.tmp"
    expired_tmp.write_bytes(b"stale")
    expired_part = static_dir / ".replay_expired_123.part"
    expired_part.write_bytes(b"partial")
    for p in (expired_tmp, expired_part, published_paths[0], published_paths[1]):
        os.utime(p, (old_ts, old_ts))

    newest_path, _ = publish_static_video(
        src_mp4,
        static_dir,
        max_keep=3,
        active_filenames=(published_paths[0].name,),
    )
    assert newest_path is not None and newest_path.exists()
    assert not expired_tmp.exists()
    assert not expired_part.exists()
    assert active_part.exists()
    assert published_paths[0].exists(), "Pinned active replay must survive cleanup even if old"
    assert not published_paths[1].exists(), "Unpinned expired replay beyond max_keep should be pruned"

    # 3) Oversized file falls back cleanly to local path without leaving large static artifacts
    disk_fb, url_fb = publish_static_video(
        src_mp4,
        static_dir,
        max_keep=3,
        max_static_bytes=100,
    )
    assert disk_fb is None
    assert url_fb == str(src_mp4)
    assert active_part.exists()


def test_starlette_app_static_route_range_requests_and_seeking(tmp_path):
    """Verify Streamlit's /app/static/ Starlette route serves 206 Partial Content & seeking bytes."""
    real_mp4 = Path("outputs/session_15_MVI_20011_annotated.mp4")
    if real_mp4.exists():
        src_mp4 = real_mp4
    else:
        src_mp4 = tmp_path / "synthetic.mp4"
        w = VideoWriter(src_mp4, fps=25.0, width=160, height=120)
        for i in range(15):
            w.write(np.full((120, 160, 3), 30 + i * 5, dtype=np.uint8))
        w.close()

    fake_app_py = tmp_path / "app.py"
    fake_app_py.write_text("# test entrypoint\n")
    static_dir = tmp_path / "static"
    disk_path, static_url = publish_static_video(src_mp4, static_dir, max_keep=2)
    assert disk_path is not None

    starlette_app = Starlette(
        routes=create_app_static_serving_routes(str(fake_app_py), base_url="")
    )
    client = TestClient(starlette_app)
    raw_bytes = disk_path.read_bytes()
    total_size = len(raw_bytes)

    full_resp = client.get(static_url)
    assert full_resp.status_code == 200
    assert full_resp.headers.get("accept-ranges") == "bytes"
    assert full_resp.headers.get("content-type") == "video/mp4"
    assert int(full_resp.headers.get("content-length", "0")) == total_size
    assert "etag" in full_resp.headers
    assert "last-modified" in full_resp.headers

    # Initial byte-range request (header/moov probe)
    head_end = min(1023, total_size - 1)
    r_head = client.get(static_url, headers={"Range": f"bytes=0-{head_end}"})
    assert r_head.status_code == 206
    assert r_head.headers.get("content-range") == f"bytes 0-{head_end}/{total_size}"
    assert r_head.content == raw_bytes[: head_end + 1]

    # Mid-file seek request
    mid_start = total_size // 2
    mid_end = min(mid_start + 4095, total_size - 1)
    r_seek = client.get(static_url, headers={"Range": f"bytes={mid_start}-{mid_end}"})
    assert r_seek.status_code == 206
    assert r_seek.headers.get("content-range") == f"bytes {mid_start}-{mid_end}/{total_size}"
    assert r_seek.content == raw_bytes[mid_start : mid_end + 1]

    # Path traversal / disallowed paths cannot read files outside static_dir
    r_trav = client.get("/app/static/../app.py")
    assert r_trav.status_code in (400, 404)


def test_cloud_config_packages_gitignore_and_app_replay(tmp_path):
    """Confirm static serving config, packages.txt, .gitignore, and st.video /app/static/ replay."""
    config_text = Path(".streamlit/config.toml").read_text()
    assert "enableStaticServing = true" in config_text

    pkgs = [ln.strip() for ln in Path("packages.txt").read_text().splitlines() if ln.strip()]
    assert pkgs == ["libgl1", "libglib2.0-0", "ffmpeg"]

    gitignore_text = Path(".gitignore").read_text()
    assert "static/*.mp4" in gitignore_text

    sample_mp4 = tmp_path / "completed.mp4"
    w = VideoWriter(sample_mp4, fps=25.0, width=160, height=120)
    for _ in range(4):
        w.write(np.full((120, 160, 3), 80, dtype=np.uint8))
    w.close()

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "static"
    before_static = set(static_dir.glob("replay_*.mp4")) if static_dir.exists() else set()

    try:
        app_path = repo_root / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=20)
        at.run()
        assert not at.exception

        vid_inputs = [ti.value for ti in at.text_input if ti.label == "Video or Frame Dir Path"]
        src_vid = vid_inputs[0] if vid_inputs else ""
        cur_a, cur_b = at.session_state["scene_line_current"]
        sig = (
            src_vid or "",
            round(float(cur_a[0]), 4),
            round(float(cur_a[1]), 4),
            round(float(cur_b[0]), 4),
            round(float(cur_b[1]), 4),
            str(at.session_state["scene_direction"]),
            round(float(at.session_state["scene_conf"]), 3),
            round(float(at.session_state["scene_park_thresh"]), 2),
            round(float(at.session_state["scene_park_radius"]), 2),
            int(at.session_state["scene_max_frames"]),
            tuple(),
        )
        at.session_state["completed_video_run"] = {
            "session_id": 1,
            "annotated_video_path": str(sample_mp4),
            "final_frame_jpeg": None,
            "analytics": {
                "video_path": src_vid,
                "processed_frames": 4,
                "total_vehicles_detected": 0,
                "total_vehicles_passed": 0,
            },
            "elapsed_sec": 0.1,
            "processing_fps": 40.0,
            "status": "COMPLETED",
            "config_signature": sig,
            "direction_label": "Direction A -> B",
        }
        at.run()
        assert not at.exception
        videos_first = at.get("video")
        assert len(videos_first) == 1
        first_url = videos_first[0].proto.url
        assert first_url.startswith("/app/static/replay_")

        at.run()
        assert not at.exception
        videos_second = at.get("video")
        assert len(videos_second) == 1
        assert videos_second[0].proto.url == first_url

        # Confirm replay published once into ./static/ (not MemoryMediaFileStorage)
        created_static = (set(static_dir.glob("replay_*.mp4")) if static_dir.exists() else set()) - before_static
        assert len(created_static) == 1
        expected_name = next(iter(created_static)).name
        assert first_url == f"/app/static/{expected_name}"
    finally:
        if static_dir.exists():
            for p in set(static_dir.glob("replay_*.mp4")) - before_static:
                p.unlink(missing_ok=True)
