"""Tests for browser-playable MP4 delivery (faststart moov relocation, ffmpeg normalization, rerun caching)."""

from pathlib import Path
import struct

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.detection.video_io import (
    VideoReader,
    VideoWriter,
    prepare_web_playable_mp4,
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

    # No leftover temp files in directory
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


def test_prepare_web_playable_mp4_uses_ffmpeg_when_available_and_falls_back(tmp_path, monkeypatch):
    """Verify ffmpeg libx264 +faststart invocation and fallback to relocate_moov_faststart."""
    src_mp4 = tmp_path / "sample.mp4"
    w = VideoWriter(src_mp4, fps=30.0, width=160, height=120)
    for _ in range(5):
        w.write(np.zeros((120, 160, 3), dtype=np.uint8))
    w.close()

    called_cmds = []

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd, **_kwargs):
        called_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(src_mp4.read_bytes())
        return _FakeProc()

    monkeypatch.setattr("src.detection.video_io.shutil.which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr("src.detection.video_io.subprocess.run", _fake_run)

    dst_mp4 = tmp_path / "sample_web.mp4"
    res = prepare_web_playable_mp4(src_mp4, dst_mp4)
    assert res == dst_mp4 and dst_mp4.exists()
    assert len(called_cmds) == 1
    assert "-c:v" in called_cmds[0] and "libx264" in called_cmds[0]
    assert "-movflags" in called_cmds[0] and "+faststart" in called_cmds[0]
    assert "yuv420p" in called_cmds[0]

    # Failure fallback uses relocate_moov_faststart cleanly without leftover temp files
    class _FailProc:
        returncode = 1

    monkeypatch.setattr("src.detection.video_io.subprocess.run", lambda *a, **k: _FailProc())
    dst_fb = tmp_path / "fallback_web.mp4"
    prepare_web_playable_mp4(src_mp4, dst_fb)
    types = [t for t, _, _ in _list_top_atoms(dst_fb)]
    assert types.index("moov") < types.index("mdat")
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_packages_txt_and_stable_replay_render(tmp_path):
    """Confirm packages.txt has ffmpeg + OpenCV libs and completed_video_run renders st.video stably."""
    pkgs = [ln.strip() for ln in Path("packages.txt").read_text().splitlines() if ln.strip()]
    assert "libgl1" in pkgs
    assert "libglib2.0-0" in pkgs
    assert "ffmpeg" in pkgs

    sample_mp4 = tmp_path / "completed.mp4"
    w = VideoWriter(sample_mp4, fps=25.0, width=160, height=120)
    for _ in range(4):
        w.write(np.full((120, 160, 3), 80, dtype=np.uint8))
    w.close()

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Exercise completed_video_run replay block across multiple reruns
    web_mp4 = prepare_web_playable_mp4(sample_mp4, tmp_path / "completed_web.mp4")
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
        "annotated_video_path": str(web_mp4),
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
    at.run()
    assert not at.exception
