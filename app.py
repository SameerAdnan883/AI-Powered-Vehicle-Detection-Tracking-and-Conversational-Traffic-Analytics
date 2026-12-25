"""Vehicle Intelligence Command Center — Streamlit UI for Scene Setup, Live Monitoring & Analytics."""

from __future__ import annotations

import base64
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.engine import TrafficChatbot
from src.components.counting_line_canvas import (
    DIAGONAL_PRESET_LINE,
    apply_canvas_event,
    clear_parking_zones,
    commit_line_state,
    counting_line_canvas,
    delete_parking_zone,
    init_line_state,
    rename_parking_zone,
    reset_line_state,
    set_current_line,
    sync_video_source_line,
    zones_to_config_polygons,
)
from src.config import SceneAnalyticsConfig, Settings, get_settings
from src.counting.line_counter import DIRECTION_DISPLAY_LABELS
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.detector import VehicleDetector
from src.detection.video_io import prepare_web_playable_mp4, publish_static_video
from src.detection.video_source import (
    IPCameraSource,
    LocalCameraSource,
    extract_first_valid_frame,
    sanitize_stream_url,
    probe_live_camera_connection,
)
from src.detection.visualizer import draw_scene_preview
from src.pipeline import TrafficPipeline

st.set_page_config(
    page_title="Vehicle Intelligence Command Center",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_data(show_spinner=False)
def _load_background_image_b64() -> str:
    img_path = Path(__file__).resolve().parent / "backgroun_image.jpeg"
    if not img_path.exists():
        return ""
    return base64.b64encode(img_path.read_bytes()).decode("ascii")


_BG_B64 = _load_background_image_b64()
_BG_IMAGE_CSS = (
    f'background-image: url("data:image/jpeg;base64,{_BG_B64}");'
    if _BG_B64
    else ""
)

# ---------------------------------------------------------------------------
# Tactical Dark Command Center Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .stApp {
        background-color: #090d16;
        __BG_IMAGE_CSS__
        background-size: cover;
        background-position: center center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        color: #e2e8f0;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f1623;
        border-right: 1px solid #1e293b;
    }
    .cmd-header {
        background: linear-gradient(90deg, #0f172a 0%, #111827 100%);
        border: 1px solid #1e3a5f;
        border-left: 4px solid #00e5ff;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 14px;
    }
    .cmd-title {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #f8fafc;
        margin: 0 0 8px 0;
    }
    .cmd-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.74rem;
        padding: 3px 9px;
        border-radius: 4px;
        border: 1px solid #334155;
        background-color: #0b1220;
        color: #cbd5e1;
    }
    .pill-green { border-color: #166534; color: #4ade80; background-color: #052e16; }
    .pill-cyan  { border-color: #0e7490; color: #22d3ee; background-color: #082f49; }
    .pill-amber { border-color: #92400e; color: #fbbf24; background-color: #271704; }
    .pill-red   { border-color: #991b1b; color: #f87171; background-color: #2a0a0a; }
    .proc-status-bar {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.80rem;
        background-color: #0f172a;
        border: 1px solid #1e3a5f;
        border-left: 3px solid #22c55e;
        border-radius: 5px;
        padding: 8px 12px;
        margin-top: 8px;
        color: #e2e8f0;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-top: 2px solid #00e5ff;
        border-radius: 6px;
        padding: 10px 14px;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #0f1623;
        padding: 6px;
        border-radius: 6px;
        border: 1px solid #1e293b;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-weight: 600;
        color: #94a3b8;
        border-radius: 4px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #082f49 !important;
        color: #22d3ee !important;
        border: 1px solid #0284c7 !important;
    }
</style>
""".replace("__BG_IMAGE_CSS__", _BG_IMAGE_CSS),
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Services & Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def _get_services() -> Tuple[Settings, TrafficRepository, TrafficAnalyticsService, TrafficChatbot, TrafficPipeline]:
    settings = get_settings()
    db_manager = DatabaseManager(settings.database_url)
    repo = TrafficRepository(db_manager)
    analytics = TrafficAnalyticsService(db_manager)
    chatbot = TrafficChatbot(analytics_service=analytics, repository=repo, settings=settings)
    pipeline = TrafficPipeline(settings=settings, db_manager=db_manager)
    return settings, repo, analytics, chatbot, pipeline


def _encode_preview_jpeg(
    frame_bgr: np.ndarray, max_width: int = 720, quality: int = 80
) -> bytes:
    """Downscale wide/4K frames and encode as JPEG bytes for fast Streamlit updates."""
    h, w = frame_bgr.shape[:2]
    target = frame_bgr
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        target = cv2.resize(frame_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", target, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        return buf.tobytes()
    return cv2.imencode(".png", target)[1].tobytes()


@st.cache_data(show_spinner=False)
def _cached_first_frame(video_path: str, file_mtime: float, default_fps: float):
    """Extract and cache the first valid frame without processing the entire video."""
    _ = file_mtime
    return extract_first_valid_frame(video_path, default_fps=default_fps)


_STATIC_MEDIA_DIR = Path(__file__).resolve().parent / "static"
_ACTIVE_REPLAY_LOCK = threading.Lock()
_ACTIVE_REPLAY_FILES: Dict[str, str] = {}


def _get_replay_client_id() -> str:
    """Return a stable per-session identifier for active static-replay retention."""
    cid = st.session_state.get("replay_client_id")
    if not cid:
        cid = secrets.token_hex(8)
        st.session_state["replay_client_id"] = cid
    return str(cid)


def _current_active_replay_names() -> Tuple[str, ...]:
    """Snapshot static filenames actively referenced by open Streamlit sessions."""
    with _ACTIVE_REPLAY_LOCK:
        return tuple(sorted(set(_ACTIVE_REPLAY_FILES.values())))


def _touch_active_replay(disk_path_str: str) -> None:
    """Pin an active replay file for this session and refresh its mtime."""
    if not disk_path_str:
        return
    p = Path(disk_path_str)
    cid = _get_replay_client_id()
    with _ACTIVE_REPLAY_LOCK:
        _ACTIVE_REPLAY_FILES[cid] = p.name
    if p.exists():
        try:
            os.utime(p, None)
        except OSError:
            pass


def _release_active_replay() -> None:
    """Release this session's active replay pin when leaving completed-video playback."""
    cid = st.session_state.get("replay_client_id")
    if cid:
        with _ACTIVE_REPLAY_LOCK:
            _ACTIVE_REPLAY_FILES.pop(str(cid), None)


@st.cache_data(show_spinner=False, max_entries=6)
def _get_web_playable_video_path(video_path: str, file_mtime: float, file_size: int) -> str:
    """Prepare and cache a browser-streamable H.264 (+faststart) MP4 path once per processed run."""
    _ = (file_mtime, file_size)
    src = Path(video_path)
    web_dst = src.with_name(f"{src.stem}_web.mp4")
    return str(prepare_web_playable_mp4(src, web_dst))


@st.cache_data(show_spinner=False, max_entries=8)
def _publish_replay_static(video_path: str, file_mtime: float, file_size: int) -> Tuple[str, str]:
    """Publish completed processed MP4 once into ./static/ for chunked /app/static/ Range delivery."""
    _ = (file_mtime, file_size)
    disk_path, video_src = publish_static_video(
        video_path,
        static_dir=_STATIC_MEDIA_DIR,
        max_keep=3,
        active_filenames=_current_active_replay_names(),
    )
    return (str(disk_path) if disk_path is not None else "", video_src)


def _resolve_replay_video_source(video_path: str) -> str:
    """Resolve the browser playback URL/path for a completed processed video."""
    src = Path(video_path)
    stat = src.stat()
    disk_path_str, video_src = _publish_replay_static(str(src), stat.st_mtime, stat.st_size)
    if disk_path_str and not Path(disk_path_str).exists():
        _publish_replay_static.clear()
        disk_path_str, video_src = _publish_replay_static(str(src), stat.st_mtime, stat.st_size)
    _touch_active_replay(disk_path_str)
    return video_src


@st.cache_data(ttl=20, show_spinner=False)
def _check_ollama_status(base_url: str, model_name: str) -> Tuple[bool, str]:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.0)
        resp.raise_for_status()
        names = [m.get("name", "") for m in resp.json().get("models", [])]
        if any(model_name in n for n in names):
            return True, f"ONLINE ({model_name})"
        return False, f"NO MODEL ({model_name})"
    except Exception:
        return False, "OFFLINE (FALLBACK)"


def _init_session_state(settings: Settings) -> None:
    init_line_state(st.session_state)
    defaults = {
        "operating_mode": "VIDEO MODE",
        "scene_direction": "a_to_b",
        "canvas_tool_mode": "draw",
        "scene_conf": float(settings.detector_confidence),
        "scene_park_thresh": float(settings.parking_threshold_sec),
        "scene_park_radius": float(settings.parking_stationary_radius_px),
        "scene_max_frames": 0,
        "video_run_requested": False,
        "video_processing_active": False,
        "video_stop_requested": False,
        "completed_video_run": None,
        "live_cam_type": "Local Camera",
        "live_cam_index": 0,
        "live_ip_url": "",
        "live_max_frames": 300,
        "live_connected": False,
        "live_status_msg": "Not connected",
        "live_preview_frame": None,
        "live_preview_meta": None,
        "live_monitoring_active": False,
        "live_stop_requested": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_counting_line() -> None:
    reset_line_state(st.session_state)


def _apply_diagonal_preset() -> None:
    set_current_line(
        st.session_state,
        DIAGONAL_PRESET_LINE[0],
        DIAGONAL_PRESET_LINE[1],
        bump_epoch=True,
    )


def _queue_video_run() -> None:
    if not st.session_state.get("video_processing_active"):
        st.session_state["video_run_requested"] = True


def _render_interactive_preview(
    preview_frame: np.ndarray,
    preview_meta,
    scene_cfg: SceneAnalyticsConfig,
    canvas_key: str,
) -> None:
    """Render first/live frame detections + ROIs inside stable interactive counting-line canvas."""
    preview_detector = pipeline.get_or_create_detector(
        confidence_threshold=float(st.session_state["scene_conf"]),
        warmup=True,
    )
    preview_dets = preview_detector.detect_frame(
        preview_frame,
        frame_index=1,
        min_confidence=float(st.session_state["scene_conf"]),
    )
    px_zone = scene_cfg.to_pixel_monitored_zone(preview_meta.width, preview_meta.height)

    # Interactive parking zones and counting line are rendered interactively on HTML5 Canvas
    bg_bgr = draw_scene_preview(
        frame=preview_frame,
        detections=preview_dets,
        counting_line=None,
        selected_direction=scene_cfg.counting_direction,
        parking_zones=None,
        monitored_zone=px_zone,
        parking_threshold_sec=scene_cfg.parking_threshold_sec,
        include_counting_line=False,
    )

    line_a, line_b = st.session_state["scene_line_current"]
    zones_state = list(st.session_state.get("scene_parking_zones") or [])
    canvas_val = counting_line_canvas(
        frame_bgr=bg_bgr,
        ax=float(line_a[0]),
        ay=float(line_a[1]),
        bx=float(line_b[0]),
        by=float(line_b[1]),
        direction=str(scene_cfg.counting_direction),
        tool_mode=str(st.session_state["canvas_tool_mode"]),
        epoch=int(st.session_state["scene_line_epoch"]),
        ack_event_id=st.session_state.get("scene_line_ack_event_id"),
        parking_zones=zones_state,
        selected_zone_id=st.session_state.get("scene_selected_zone_id"),
        zone_next_num=int(st.session_state.get("scene_zone_next_num", 1)),
        key=canvas_key,
    )
    if apply_canvas_event(st.session_state, canvas_val):
        st.rerun()

    cur_a, cur_b = st.session_state["scene_line_current"]
    zones_count = len(st.session_state.get("scene_parking_zones") or [])
    st.caption(
        f"Preview Detections (>= {st.session_state['scene_conf']:.2f}): {len(preview_dets)} vehicle(s) | "
        f"Active Line: A({cur_a[0]:.2f}, {cur_a[1]:.2f}) → B({cur_b[0]:.2f}, {cur_b[1]:.2f}) | "
        f"Parking Zones: {zones_count}"
    )


def _build_scene_config() -> SceneAnalyticsConfig:
    cur_a, cur_b = st.session_state["scene_line_current"]
    zones_poly = zones_to_config_polygons(st.session_state.get("scene_parking_zones") or [])
    return SceneAnalyticsConfig(
        counting_line_name="main_road_line",
        counting_line_start=(float(cur_a[0]), float(cur_a[1])),
        counting_line_end=(float(cur_b[0]), float(cur_b[1])),
        counting_direction=str(st.session_state["scene_direction"]),
        detector_confidence=float(st.session_state["scene_conf"]),
        parking_zones=zones_poly,
        parking_stationary_radius_px=float(st.session_state["scene_park_radius"]),
        parking_threshold_sec=float(st.session_state["scene_park_thresh"]),
    )


def _current_config_signature(video_path: Optional[str]) -> Tuple:
    cur_a, cur_b = st.session_state["scene_line_current"]
    zones_sig = tuple(
        (
            str(z.get("name", "")),
            round(float(z.get("x1", 0.0)), 4),
            round(float(z.get("y1", 0.0)), 4),
            round(float(z.get("x2", 0.0)), 4),
            round(float(z.get("y2", 0.0)), 4),
        )
        for z in (st.session_state.get("scene_parking_zones") or [])
    )
    return (
        video_path or "",
        round(float(cur_a[0]), 4),
        round(float(cur_a[1]), 4),
        round(float(cur_b[0]), 4),
        round(float(cur_b[1]), 4),
        str(st.session_state["scene_direction"]),
        round(float(st.session_state["scene_conf"]), 3),
        round(float(st.session_state["scene_park_thresh"]), 2),
        round(float(st.session_state["scene_park_radius"]), 2),
        int(st.session_state["scene_max_frames"]),
        zones_sig,
    )


settings, repo, analytics_svc, chatbot, pipeline = _get_services()
_init_session_state(settings)
ollama_ok, ollama_label = _check_ollama_status(settings.ollama_base_url, settings.ollama_model)

# ---------------------------------------------------------------------------
# Sidebar: Operating Mode, Source Selection & Stored Sessions
# ---------------------------------------------------------------------------
st.sidebar.markdown("### COMMAND INPUTS")
operating_mode = st.sidebar.radio(
    "Operating Mode",
    options=["VIDEO MODE", "LIVE CAMERA MODE"],
    key="operating_mode",
    horizontal=True,
)

selected_video_path: Optional[str] = None
if operating_mode == "VIDEO MODE":
    default_samples = [
        p
        for p in ("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4",)
        if Path(p).exists()
    ]
    video_input_method = st.sidebar.radio("Video Source", ["Select Local Path", "Upload Video"])
    if video_input_method == "Select Local Path":
        default_val = default_samples[0] if default_samples else ""
        selected_video_path = st.sidebar.text_input("Video or Frame Dir Path", value=default_val)
    else:
        uploaded = st.sidebar.file_uploader("Upload MP4 / AVI / MOV", type=["mp4", "avi", "mov"])
        if uploaded is not None:
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)
            dest = upload_dir / uploaded.name
            upload_sig = (uploaded.name, getattr(uploaded, "size", None))
            if st.session_state.get("last_uploaded_sig") != upload_sig or not dest.exists():
                dest.write_bytes(uploaded.getvalue())
                st.session_state["last_uploaded_sig"] = upload_sig
            selected_video_path = str(dest)
    sync_video_source_line(st.session_state, selected_video_path)
else:
    st.sidebar.markdown("#### Live Camera Configuration")
    cam_type = st.sidebar.radio(
        "Camera Source Type",
        options=["Local Camera", "IP Webcam"],
        key="live_cam_type",
    )
    if cam_type == "Local Camera":
        st.sidebar.number_input("Camera Device Index", min_value=0, max_value=8, step=1, key="live_cam_index")
        st.sidebar.caption("Note: macOS camera permissions may be required for Terminal / Python.")
    else:
        st.sidebar.text_input(
            "Stream URL (MJPEG / HTTP / RTSP)",
            key="live_ip_url",
            type="password",
            placeholder="http://192.168.1.50:8080/video",
            help="Credentials in URLs are never written to SQLite or application logs.",
        )
        if st.session_state["live_ip_url"]:
            st.sidebar.caption(f"Target: `{sanitize_stream_url(st.session_state['live_ip_url'])}`")

    st.sidebar.number_input(
        "Live Frame Cap (0 = continuous until Stop)",
        min_value=0,
        max_value=50000,
        step=50,
        key="live_max_frames",
    )

    col_c1, col_c2 = st.sidebar.columns(2)
    if col_c1.button("Test Connection", width="stretch"):
        mode_key = "local_camera" if cam_type == "Local Camera" else "ip_camera"
        ok, msg, frame, meta = probe_live_camera_connection(
            mode=mode_key,
            camera_index=int(st.session_state["live_cam_index"]),
            stream_url=str(st.session_state["live_ip_url"]),
            default_fps=settings.video_default_fps,
        )
        st.session_state["live_connected"] = ok
        st.session_state["live_status_msg"] = msg
        st.session_state["live_preview_frame"] = frame
        st.session_state["live_preview_meta"] = meta

    if st.session_state["live_connected"]:
        st.sidebar.success(st.session_state["live_status_msg"])
    elif st.session_state["live_status_msg"] != "Not connected":
        st.sidebar.warning(st.session_state["live_status_msg"])

st.sidebar.markdown("---")
st.sidebar.markdown("### STORED SESSIONS")
sessions = analytics_svc.list_sessions_summary()
if sessions:
    labels = {
        s["session_id"]: f"#{s['session_id']} — {s['session_name']} [{s['status']}] ({s['processed_frames']}f)"
        for s in sessions
    }
    session_ids = list(labels.keys())
    default_idx = 0
    if st.session_state.get("active_session_id") in session_ids:
        default_idx = session_ids.index(st.session_state["active_session_id"])
    chosen_id = st.sidebar.selectbox(
        "Inspect Historical Session (DB Only)",
        options=session_ids,
        index=default_idx,
        format_func=lambda sid: labels[sid],
    )
    st.session_state["active_session_id"] = chosen_id
else:
    st.sidebar.info("No stored sessions yet.")

active_sid = st.session_state.get("active_session_id")

# ---------------------------------------------------------------------------
# Command Center Status Header
# ---------------------------------------------------------------------------
active_session_label = f"SESSION #{active_sid}" if active_sid is not None else "NO SESSION"
llm_pill_cls = "pill-green" if ollama_ok else "pill-amber"
mode_pill_cls = "pill-cyan" if operating_mode == "VIDEO MODE" else "pill-amber"
live_badge = (
    '<span class="pill pill-red">LIVE STREAM ACTIVE</span>'
    if st.session_state["live_monitoring_active"]
    else ""
)

st.markdown(
    f"""
<div class="cmd-header">
  <div class="cmd-title">VEHICLE INTELLIGENCE COMMAND CENTER</div>
  <div class="cmd-pills">
    <span class="pill pill-green">SYSTEM: OPERATIONAL</span>
    <span class="pill {mode_pill_cls}">MODE: {operating_mode}</span>
    <span class="pill pill-cyan">{active_session_label}</span>
    <span class="pill pill-green">DETECTOR: {Path(settings.detector_model_path).name}</span>
    <span class="pill pill-green">TRACKER: BYTETRACK</span>
    <span class="pill pill-green">DB: SQLITE WAL</span>
    <span class="pill {llm_pill_cls}">LLM: {ollama_label}</span>
    {live_badge}
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main 4-Tab Navigation (Scene Setup MUST be first)
# ---------------------------------------------------------------------------
tab_setup, tab_analytics, tab_events, tab_chat = st.tabs(
    ["1. Scene Setup", "2. Analytics Overview", "3. Tracks & Events", "4. Conversational Chatbot"]
)

# ===========================================================================
# TAB 1 — SCENE SETUP (First-Frame Preview + In-Place Video Processing)
# ===========================================================================
with tab_setup:
    col_ctrl, col_prev = st.columns([1.05, 1.65], gap="large")

    with col_ctrl:
        st.subheader("COUNTING LINE EDITOR")
        st.caption("Draw a line across the road. Drag its endpoints to adjust the counting boundary.")

        st.radio(
            "Canvas Interaction Mode",
            options=["draw", "move", "parking_zone"],
            format_func=lambda m: (
                "Draw Line (click & drag to draw, or drag A/B)"
                if m == "draw"
                else (
                    "Move Line (drag line or A/B handles)"
                    if m == "move"
                    else "Parking Zones (draw, resize & move rectangles)"
                )
            ),
            key="canvas_tool_mode",
        )

        btn_reset, btn_diag = st.columns(2)
        btn_reset.button("Reset Line", on_click=_reset_counting_line, width="stretch")
        btn_diag.button("Diagonal Preset", on_click=_apply_diagonal_preset, width="stretch")

        st.caption(
            f"Active Line: `A({st.session_state['scene_line_ax']:.2f}, {st.session_state['scene_line_ay']:.2f})` → "
            f"`B({st.session_state['scene_line_bx']:.2f}, {st.session_state['scene_line_by']:.2f})`"
        )

        with st.expander("PARKING ZONE EDITOR", expanded=False):
            st.caption("Switch mode to 'Parking Zones' above and drag on the preview to create, resize, or move ROIs.")
            pz_list = list(st.session_state.get("scene_parking_zones") or [])
            pz_sel = st.session_state.get("scene_selected_zone_id")

            col_pz1, col_pz2 = st.columns(2)
            if col_pz1.button(
                "Delete Selected Zone",
                disabled=(pz_sel is None),
                width="stretch",
            ):
                if pz_sel and delete_parking_zone(st.session_state, pz_sel, bump_epoch=True):
                    st.rerun()
            if col_pz2.button(
                "Clear All Zones",
                disabled=(len(pz_list) == 0),
                width="stretch",
            ):
                clear_parking_zones(st.session_state, bump_epoch=True)
                st.rerun()

            if pz_list:
                for z in pz_list:
                    zid = str(z["id"])
                    zcolor = str(z.get("color", "#f59e0b"))
                    is_sel = zid == pz_sel
                    border_style = f"2px solid {zcolor}" if is_sel else "1px solid #334155"
                    st.markdown(
                        f"<div style='display:flex;align-items:center;gap:8px;padding:3px 8px;"
                        f"border-radius:4px;border:{border_style};background:#0b1220;margin-top:4px;'>"
                        f"<span style='width:10px;height:10px;border-radius:2px;background:{zcolor};"
                        f"display:inline-block;'></span>"
                        f"<span style='font-size:0.78rem;color:#e2e8f0;'><b>{z['name']}</b> "
                        f"({z['x1']:.2f},{z['y1']:.2f})→({z['x2']:.2f},{z['y2']:.2f})"
                        f"{' [SELECTED]' if is_sel else ''}</span></div>",
                        unsafe_allow_html=True,
                    )
                    c_name, c_sel, c_del = st.columns([2.2, 0.8, 0.8])
                    new_zname = c_name.text_input(
                        f"Rename {zid}",
                        value=str(z["name"]),
                        key=f"pz_name_{zid}",
                        label_visibility="collapsed",
                    )
                    if new_zname.strip() and new_zname.strip() != str(z["name"]):
                        if rename_parking_zone(st.session_state, zid, new_zname.strip(), bump_epoch=True):
                            st.rerun()
                    if c_sel.button("Sel", key=f"pz_sel_{zid}", width="stretch"):
                        st.session_state["scene_selected_zone_id"] = zid
                        st.session_state["scene_line_epoch"] = int(st.session_state.get("scene_line_epoch", 0)) + 1
                        st.rerun()
                    if c_del.button("Del", key=f"pz_del_{zid}", width="stretch"):
                        delete_parking_zone(st.session_state, zid, bump_epoch=True)
                        st.rerun()
            else:
                st.caption("No parking zones configured. Draw rectangles directly on the preview to monitor parking.")

        st.markdown("**SELECT COUNTING DIRECTION**")
        st.radio(
            "Active Flow Direction to Count",
            options=["a_to_b", "b_to_a"],
            format_func=lambda d: DIRECTION_DISPLAY_LABELS[d],
            key="scene_direction",
            help="Opposite-direction vehicles remain detected and tracked, but only the selected direction increments the primary line count.",
        )

        with st.expander("DETECTOR & TEMPORAL PROCESSING PARAMETERS", expanded=False):
            st.slider("Detection Confidence Threshold", 0.15, 0.85, step=0.05, key="scene_conf")
            st.slider(
                "Parking Stationary Duration Threshold (sec)",
                1.0,
                30.0,
                step=0.5,
                key="scene_park_thresh",
                help="Temporal processing setting: vehicles stationary inside a parking ROI for at least this duration are classified as potentially_parked.",
            )
            st.slider(
                "Parking Stationary Radius (px)",
                4.0,
                30.0,
                step=1.0,
                key="scene_park_radius",
                help="Temporal jitter tolerance for stationary dwell tracking.",
            )
            if operating_mode == "VIDEO MODE":
                st.number_input("Max Frames to Process (0 = full video)", min_value=0, max_value=50000, step=25, key="scene_max_frames")

        st.info(
            "Static preview shows live detector confidence filtering, line endpoints A/B, direction arrows, and configured ROIs. "
            "Parking status requires temporal dwell across multiple frames and is never fabricated from a single frame."
        )

    with col_prev:
        st.subheader("Live Scene Preview")
        scene_cfg = _build_scene_config()

        if operating_mode == "VIDEO MODE":
            current_sig = _current_config_signature(selected_video_path)
            completed_run = st.session_state.get("completed_video_run")
            run_requested = bool(st.session_state.get("video_run_requested"))

            if run_requested and not st.session_state["video_processing_active"]:
                st.session_state["video_run_requested"] = False
                if not selected_video_path or not Path(selected_video_path).exists():
                    st.error("Please select a valid video path first.")
                else:
                    commit_line_state(st.session_state)
                    scene_cfg = _build_scene_config()
                    st.session_state["video_processing_active"] = True
                    st.session_state["video_stop_requested"] = False
                    settings.detector_confidence = float(st.session_state["scene_conf"])

                    preview_caption_slot = st.empty()
                    preview_media_slot = st.empty()
                    processing_status_slot = st.empty()
                    processing_progress_slot = st.empty()

                    preview_caption_slot.caption(
                        f"Processing: `{Path(selected_video_path).name}` | "
                        f"Direction: `{DIRECTION_DISPLAY_LABELS[scene_cfg.counting_direction]}` | "
                        f"Conf: `{scene_cfg.detector_confidence:.2f}` | "
                        f"Parking Dwell: `{scene_cfg.parking_threshold_sec:.1f}s`"
                    )

                    last_ui_ts = {"t": 0.0}
                    last_frame_bgr = {"img": None}

                    def _on_video_frame(frame_idx: int, annotated_bgr: np.ndarray, stats: dict) -> None:
                        last_frame_bgr["img"] = annotated_bgr

                        now = time.monotonic()
                        total_f = int(stats.get("total_frames") or 0)
                        if frame_idx == 1 or (now - last_ui_ts["t"]) >= 0.20 or (total_f > 0 and frame_idx >= total_f):
                            last_ui_ts["t"] = now
                            preview_media_slot.image(
                                _encode_preview_jpeg(annotated_bgr, max_width=720, quality=80),
                                caption=f"Processing Frame {frame_idx}" + (f" / {total_f}" if total_f > 0 else ""),
                                width="stretch",
                            )
                            pct = (100.0 * frame_idx / total_f) if total_f > 0 else 0.0
                            processing_status_slot.markdown(
                                f"""
                                <div class="proc-status-bar">
                                  <b>STATUS:</b> PROCESSING &nbsp;|&nbsp;
                                  <b>FRAME:</b> {frame_idx}{f'/{total_f}' if total_f > 0 else ''} ({pct:.1f}%) &nbsp;|&nbsp;
                                  <b>SPEED:</b> {stats.get('processing_fps', 0.0):.1f} FPS &nbsp;|&nbsp;
                                  <b>VEHICLES:</b> {stats.get('unique_vehicles', 0)} &nbsp;|&nbsp;
                                  <b>COUNT ({DIRECTION_DISPLAY_LABELS[scene_cfg.counting_direction]}):</b> {stats.get('selected_count', 0)}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            if total_f > 0:
                                processing_progress_slot.progress(min(1.0, frame_idx / total_f))

                    just_completed = False
                    try:
                        result = pipeline.process_video(
                            video_path=selected_video_path,
                            scene_config=scene_cfg,
                            max_frames=int(st.session_state["scene_max_frames"]),
                            frame_callback=_on_video_frame,
                            stop_check=lambda: bool(st.session_state.get("video_stop_requested", False)),
                        )
                        final_jpg = (
                            _encode_preview_jpeg(last_frame_bgr["img"], max_width=960, quality=85)
                            if last_frame_bgr["img"] is not None
                            else None
                        )
                        durable_path = result.annotated_video_path
                        if durable_path and Path(durable_path).exists():
                            _resolve_replay_video_source(durable_path)

                        st.session_state["active_session_id"] = result.session_id
                        st.session_state["last_video"] = durable_path
                        st.session_state["last_snapshots"] = result.snapshot_paths
                        st.session_state["completed_video_run"] = {
                            "session_id": result.session_id,
                            "annotated_video_path": durable_path,
                            "final_frame_jpeg": final_jpg,
                            "analytics": result.analytics,
                            "elapsed_sec": result.elapsed_sec,
                            "processing_fps": result.processing_fps,
                            "status": result.status.upper(),
                            "config_signature": current_sig,
                            "direction_label": DIRECTION_DISPLAY_LABELS[scene_cfg.counting_direction],
                        }
                        just_completed = True
                    except Exception as exc:
                        st.error(f"Video processing failed: {exc}")
                    finally:
                        st.session_state["video_processing_active"] = False
                        st.session_state["video_stop_requested"] = False
                    if just_completed:
                        st.rerun()

            elif completed_run is not None and completed_run.get("config_signature") == current_sig:
                a = completed_run["analytics"]
                st.caption(
                    f"Completed Session #{completed_run['session_id']} | "
                    f"Source: `{Path(a.get('video_path', '')).name}` | "
                    f"Direction: `{completed_run['direction_label']}`"
                )
                if completed_run.get("final_frame_jpeg") is not None:
                    st.image(
                        completed_run["final_frame_jpeg"],
                        caption=f"Session #{completed_run['session_id']} — Final Processed Frame",
                        width="stretch",
                    )
                st.markdown(
                    f"""
                    <div class="proc-status-bar">
                      <b>STATUS:</b> {completed_run['status']} &nbsp;|&nbsp;
                      <b>SESSION:</b> #{completed_run['session_id']} &nbsp;|&nbsp;
                      <b>FRAMES:</b> {a.get('processed_frames', 0)} &nbsp;|&nbsp;
                      <b>SPEED:</b> {completed_run['processing_fps']:.1f} FPS &nbsp;|&nbsp;
                      <b>VEHICLES:</b> {a.get('total_vehicles_detected', 0)} &nbsp;|&nbsp;
                      <b>COUNT ({completed_run['direction_label']}):</b> {a.get('total_vehicles_passed', 0)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                vid_out = completed_run.get("annotated_video_path")
                if vid_out and Path(vid_out).exists():
                    st.markdown("**Processed Video Replay (Saved MP4)**")
                    st.video(_resolve_replay_video_source(vid_out), format="video/mp4")
                if st.button("Return to Interactive Counting Line Editor"):
                    _release_active_replay()
                    st.session_state["completed_video_run"] = None
                    st.rerun()
            else:
                if selected_video_path and Path(selected_video_path).exists():
                    src_p = Path(selected_video_path)
                    mtime = src_p.stat().st_mtime
                    try:
                        preview_meta, preview_frame = _cached_first_frame(
                            str(src_p), mtime, settings.video_default_fps
                        )
                        st.caption(
                            f"Source: `{src_p.name}` | "
                            f"Resolution: `{preview_meta.width}x{preview_meta.height}` | "
                            f"FPS: `{preview_meta.fps:.2f}` | "
                            f"Direction: `{DIRECTION_DISPLAY_LABELS[scene_cfg.counting_direction]}`"
                        )
                        _render_interactive_preview(
                            preview_frame=preview_frame,
                            preview_meta=preview_meta,
                            scene_cfg=scene_cfg,
                            canvas_key="video_scene_canvas",
                        )
                    except Exception as exc:
                        st.error(f"Failed to read first frame: {exc}")
                else:
                    st.warning("Select or upload a valid video file in the sidebar to preview the first frame.")

            st.markdown("---")
            btn_proc, btn_stop_vid = st.columns([3, 1])
            btn_proc.button(
                "Confirm Configuration & Process Full Video",
                type="primary",
                on_click=_queue_video_run,
                disabled=bool(st.session_state["video_processing_active"]),
                width="stretch",
            )
            if btn_stop_vid.button("Stop", width="stretch", disabled=not bool(st.session_state["video_processing_active"])):
                st.session_state["video_stop_requested"] = True

        else:
            # LIVE CAMERA MODE in the same preview container
            preview_caption_slot = st.empty()
            preview_media_slot = st.empty()
            processing_status_slot = st.empty()

            preview_frame = st.session_state.get("live_preview_frame")
            preview_meta = st.session_state.get("live_preview_meta")

            btn_start, btn_stop = st.columns(2)
            start_clicked = btn_start.button(
                "Start Live Monitoring",
                type="primary",
                disabled=bool(st.session_state["live_monitoring_active"]),
                width="stretch",
            )
            if btn_stop.button("Stop Live Monitoring", width="stretch"):
                st.session_state["live_stop_requested"] = True
                st.session_state["live_monitoring_active"] = False
                st.warning("Stop signal queued.")

            if start_clicked and not st.session_state["live_monitoring_active"]:
                commit_line_state(st.session_state)
                scene_cfg = _build_scene_config()
                st.session_state["live_monitoring_active"] = True
                st.session_state["live_stop_requested"] = False
                settings.detector_confidence = float(st.session_state["scene_conf"])

                live_src = None
                try:
                    if st.session_state["live_cam_type"] == "Local Camera":
                        live_src = LocalCameraSource(
                            camera_index=int(st.session_state["live_cam_index"]),
                            default_fps=settings.video_default_fps,
                        )
                    else:
                        live_src = IPCameraSource(
                            stream_url=str(st.session_state["live_ip_url"]),
                            default_fps=settings.video_default_fps,
                        )

                    cap_limit = int(st.session_state["live_max_frames"])
                    last_live_ui_ts = {"t": 0.0}

                    def _on_live_frame(_idx: int, ann_bgr: np.ndarray, stats: dict) -> None:
                        now = time.monotonic()
                        if _idx == 1 or (now - last_live_ui_ts["t"]) >= 0.15:
                            last_live_ui_ts["t"] = now
                            preview_media_slot.image(
                                _encode_preview_jpeg(ann_bgr, max_width=720, quality=80),
                                width="stretch",
                            )
                            processing_status_slot.markdown(
                                f"""
                                <div class="proc-status-bar">
                                  <b>STATUS:</b> LIVE STREAM &nbsp;|&nbsp;
                                  <b>SESSION:</b> #{stats['session_id']} &nbsp;|&nbsp;
                                  <b>FRAME:</b> {stats['frame_index']} &nbsp;|&nbsp;
                                  <b>SPEED:</b> {stats.get('processing_fps', 0.0):.1f} FPS &nbsp;|&nbsp;
                                  <b>VEHICLES:</b> {stats['unique_vehicles']} &nbsp;|&nbsp;
                                  <b>COUNT:</b> {stats['selected_count']} &nbsp;|&nbsp;
                                  <b>INSIDE:</b> {stats['inside']} &nbsp;|&nbsp;
                                  <b>PARKED:</b> {stats['parked']}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    result = pipeline.process_source(
                        source=live_src,
                        session_name=f"live_{live_src.source_type}",
                        scene_config=scene_cfg,
                        max_frames=cap_limit,
                        frame_callback=_on_live_frame,
                        stop_check=lambda: bool(st.session_state.get("live_stop_requested", False)),
                    )
                    st.session_state["active_session_id"] = result.session_id
                    st.session_state["last_snapshots"] = result.snapshot_paths
                    st.success(
                        f"Live Session #{result.session_id} finished ({result.status}) — "
                        f"{result.analytics.get('processed_frames', 0)} frames persisted to SQLite."
                    )
                except Exception as exc:
                    st.error(f"Live camera error: {sanitize_stream_url(str(exc))}")
                finally:
                    if live_src is not None:
                        live_src.release()
                    st.session_state["live_monitoring_active"] = False
                    st.session_state["live_stop_requested"] = False
            elif preview_frame is not None and preview_meta is not None:
                preview_caption_slot.caption(
                    f"Source: `{preview_meta.source_path}` | "
                    f"Resolution: `{preview_meta.width}x{preview_meta.height}` | "
                    f"FPS: `{preview_meta.fps:.2f}` | "
                    f"Direction: `{DIRECTION_DISPLAY_LABELS[scene_cfg.counting_direction]}`"
                )
                _render_interactive_preview(
                    preview_frame=preview_frame,
                    preview_meta=preview_meta,
                    scene_cfg=scene_cfg,
                    canvas_key="live_scene_canvas",
                )
            else:
                preview_media_slot.info(
                    "In LIVE CAMERA MODE, click **Test Connection** in the sidebar to capture a live preview frame."
                )

# ===========================================================================
# TAB 2 — ANALYTICS OVERVIEW
# ===========================================================================
with tab_analytics:
    if active_sid is None:
        st.info("Select or process a video/camera session to inspect analytics.")
    else:
        m = analytics_svc.get_session_analytics(active_sid)
        if not m.get("available"):
            st.warning(m.get("reason", "Session unavailable"))
        else:
            st.markdown(
                f"**Session #{m['session_id']} — `{m['session_name']}`** | "
                f"Source Type: `{m['source_type']}` | Counting Mode: `{m['selected_direction_label']}` | "
                f"Status: `{m['status']}`"
            )
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Unique Vehicles", m["total_vehicles_detected"])
            c2.metric("Selected Dir Count", m["total_vehicles_passed"])
            c3.metric("Opposite Info Count", m["opposite_direction_count"])
            c4.metric("Entries / Exits", f"{m['total_entries']} / {m['total_exits']}")
            c5.metric("Currently Inside", m["vehicles_currently_inside"])
            c6.metric("Potentially Parked", m["currently_parked_count"])

            col_l, col_r = st.columns(2)
            with col_l:
                st.subheader(f"Counted Vehicles ({m['selected_direction_label']})")
                st.bar_chart(
                    pd.Series(m["passed_by_category"])
                    if m["passed_by_category"]
                    else pd.Series({"none": 0})
                )
            with col_r:
                st.subheader("All Tracked Unique Vehicles by Category")
                st.bar_chart(
                    pd.Series(m["detected_by_category"])
                    if m["detected_by_category"]
                    else pd.Series({"none": 0})
                )

            if m.get("van_note"):
                st.info(m["van_note"])

            with st.expander("Stored Session Configuration Audit"):
                st.json(m.get("session_config", {}))

            snaps = st.session_state.get("last_snapshots") or []
            if snaps:
                st.subheader("Annotated Session Snapshots")
                cols = st.columns(min(3, len(snaps)))
                for col, sp in zip(cols, snaps):
                    if Path(sp).exists():
                        col.image(sp, caption=Path(sp).name, width="stretch")

# ===========================================================================
# TAB 3 — TRACKS & EVENTS
# ===========================================================================
with tab_events:
    if active_sid is None:
        st.info("No active session selected.")
    else:
        st.subheader("All Tracked Vehicles (Both Directions)")
        vehs = repo.get_session_vehicles(active_sid)
        st.dataframe(
            [
                {
                    "track_id": v.track_id,
                    "category": v.primary_category,
                    "first_frame": v.first_seen_frame,
                    "last_frame": v.last_seen_frame,
                    "max_conf": round(v.max_confidence, 3),
                }
                for v in vehs
            ],
            width="stretch",
        )

        e1, e2, e3 = st.columns(3)
        with e1:
            st.subheader("Counting Events")
            ce = repo.get_counting_events(active_sid)
            st.dataframe(
                [
                    {
                        "track_id": e.track_id,
                        "category": e.category,
                        "dir": e.direction,
                        "frame": e.frame_index,
                    }
                    for e in ce
                ],
                width="stretch",
            )
        with e2:
            st.subheader("Parking Status Log")
            pe = repo.get_parking_events(active_sid)
            st.dataframe(
                [
                    {
                        "track_id": e.track_id,
                        "status": e.status,
                        "dur_s": round(e.stationary_duration_sec, 1),
                        "frame": e.frame_index,
                    }
                    for e in pe
                ],
                width="stretch",
            )
        with e3:
            st.subheader("Entry / Exit Log")
            ee = repo.get_entry_exit_events(active_sid)
            st.dataframe(
                [
                    {
                        "track_id": e.track_id,
                        "event": e.event_type,
                        "dir": e.movement_direction,
                        "frame": e.frame_index,
                    }
                    for e in ee
                ],
                width="stretch",
            )

# ===========================================================================
# TAB 4 — CONVERSATIONAL CHATBOT
# ===========================================================================
with tab_chat:
    st.subheader("Database-Grounded Traffic Analytics Chatbot")
    st.caption("Queries SQLite session records deterministically without reprocessing video or opening live streams.")
    use_llm = st.checkbox("Use Local Ollama LLM Synthesis (falls back deterministically if offline)", value=True)

    sample_qs = [
        "How many cars have passed the camera?",
        "How many trucks and buses have passed?",
        "Are there currently any cars parked?",
        "How many vehicles entered?",
        "How many vehicles exited?",
        "Which category has the highest count?",
        "What is the total number of vehicles detected?",
        "Summarize vehicle activity.",
        "How many vehicles are currently inside?",
        "What is the difference between entries and exits?",
    ]
    chosen_sample = st.selectbox("Quick Sample Questions", ["(custom)"] + sample_qs)
    user_q = st.text_input(
        "Your Question",
        value="" if chosen_sample == "(custom)" else chosen_sample,
    )

    if st.button("Ask Chatbot", type="primary"):
        resp = chatbot.ask(user_q, session_id=active_sid, use_llm=use_llm)
        st.markdown(f"**Answer:** {resp.answer}")
        with st.expander("Grounding & Query Audit"):
            st.write(
                {
                    "intent": resp.intent,
                    "classifier_source": resp.classifier_source,
                    "llm_provider_used": resp.llm_provider_used,
                    "grounded": resp.grounded,
                    "validation_note": resp.validation_note,
                }
            )
            st.json(resp.query_results)

# ---------------------------------------------------------------------------
# Developer Credit Footer (rendered consistently across all tabs)
# ---------------------------------------------------------------------------
st.markdown(
    """
<div style="margin-top: 28px; padding-top: 12px; border-top: 1px solid rgba(148, 163, 184, 0.16); text-align: center; font-family: Georgia, 'Times New Roman', serif; font-size: 0.80rem; line-height: 1.55; color: #94a3b8; letter-spacing: 0.02em;">
  Developed by Sameer Adnan<br/>
  Contact: +91 8197359747
</div>
""",
    unsafe_allow_html=True,
)
