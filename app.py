"""Vehicle Intelligence Command Center — Streamlit UI for Scene Setup, Live Monitoring & Analytics."""

from __future__ import annotations

import math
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
    apply_canvas_event,
    clear_parking_zones,
    commit_line_state,
    counting_line_canvas,
    delete_parking_zone,
    init_line_state,
    rename_parking_zone,
    reset_line_state,
    sync_video_source_line,
    zones_to_config_polygons,
)
from src.components.live_camera_stream import (
    decode_base64_jpeg_bgr,
    encode_bgr_jpeg_base64,
    live_camera_stream,
)
from src.config import SceneAnalyticsConfig, Settings, get_settings
from src.counting.line_counter import DIRECTION_DISPLAY_LABELS
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.detector import VehicleDetector
from src.detection.video_io import VideoMetadata, prepare_web_playable_mp4, publish_static_video
from src.detection.video_source import (
    IPCameraSource,
    LocalCameraSource,
    extract_first_valid_frame,
    probe_live_camera_connection,
    sanitize_stream_url,
)
from src.detection.visualizer import draw_scene_preview
from src.pipeline import LiveCameraSessionProcessor, TrafficPipeline

st.set_page_config(
    page_title="Vehicle Intelligence Command Center",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _resolve_ui_theme() -> Optional[str]:
    """Detect active Streamlit theme ('light' or 'dark') when available."""
    try:
        theme_obj = getattr(st.context, "theme", None)
        theme_type = getattr(theme_obj, "type", None) if theme_obj is not None else None
        if theme_type in ("light", "dark"):
            return str(theme_type)
    except Exception:
        pass
    return None


def _build_command_center_css(theme_type: Optional[str]) -> str:
    """Build dual-mode (Dark + Light) enterprise CSS tokens with WCAG-safe contrast."""
    dark_vars = """
        --vic-surface: #131D31;
        --vic-surface-alt: #0F172A;
        --vic-surface-hover: #1B2942;
        --vic-border: #24324A;
        --vic-text: #F8FAFC;
        --vic-text-muted: #CBD5E1;
        --vic-accent: #38BDF8;
        --vic-accent-solid: #0EA5E9;
        --vic-info-text: #38BDF8;
        --vic-info-bg: rgba(14, 165, 233, 0.16);
        --vic-info-border: #0369A1;
        --vic-success-text: #4ADE80;
        --vic-success-bg: rgba(22, 163, 74, 0.18);
        --vic-success-border: #166534;
        --vic-warn-text: #FBBF24;
        --vic-warn-bg: rgba(217, 119, 6, 0.18);
        --vic-warn-border: #B45309;
        --vic-error-text: #F87171;
        --vic-error-bg: rgba(220, 38, 38, 0.18);
        --vic-error-border: #991B1B;
        --vic-shadow: 0 2px 8px rgba(0, 0, 0, 0.28);
        --vic-chat-bg: #080E1B;
        --vic-chat-surface: #0D1629;
        --vic-chat-border: rgba(0, 187, 249, 0.36);
        --vic-chat-accent: #00BBF9;
        --vic-chat-accent-deep: #0091C2;
        --vic-chat-teal: #00F5D4;
        --vic-chat-coral: #F15BB5;
        --vic-chat-violet: #9B5DE5;
        --vic-chat-text: #F4F9FF;
        --vic-chat-muted: #9BB3D4;
        --vic-chat-user-bg: rgba(0, 187, 249, 0.22);
        --vic-chat-bot-bg: rgba(15, 26, 48, 0.86);
    """
    light_vars = """
        --vic-surface: #FFFFFF;
        --vic-surface-alt: #F8FAFC;
        --vic-surface-hover: #EFF6FF;
        --vic-border: #CBD5E1;
        --vic-text: #0F172A;
        --vic-text-muted: #475569;
        --vic-accent: #1D4ED8;
        --vic-accent-solid: #1D4ED8;
        --vic-info-text: #1E40AF;
        --vic-info-bg: #DBEAFE;
        --vic-info-border: #93C5FD;
        --vic-success-text: #166534;
        --vic-success-bg: #DCFCE7;
        --vic-success-border: #86EFAC;
        --vic-warn-text: #92400E;
        --vic-warn-bg: #FEF3C7;
        --vic-warn-border: #FCD34D;
        --vic-error-text: #991B1B;
        --vic-error-bg: #FEE2E2;
        --vic-error-border: #FCA5A5;
        --vic-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
        --vic-chat-bg: #F3FAFF;
        --vic-chat-surface: #FFFFFF;
        --vic-chat-border: rgba(2, 132, 199, 0.28);
        --vic-chat-accent: #0284C7;
        --vic-chat-accent-deep: #0369A1;
        --vic-chat-teal: #0D9488;
        --vic-chat-coral: #DB2777;
        --vic-chat-violet: #7C3AED;
        --vic-chat-text: #0F172A;
        --vic-chat-muted: #475569;
        --vic-chat-user-bg: rgba(2, 132, 199, 0.14);
        --vic-chat-bot-bg: rgba(248, 252, 255, 0.96);
    """
    if theme_type == "light":
        root_block = f":root {{ {light_vars} }}"
    elif theme_type == "dark":
        root_block = f":root {{ {dark_vars} }}"
    else:
        root_block = f":root {{ {dark_vars} }}\n@media (prefers-color-scheme: light) {{ :root {{ {light_vars} }} }}"

    return f"""
<style>
    {root_block}
    .block-container {{
        padding-top: 1.1rem;
        padding-bottom: 1.5rem;
        max-width: 1480px;
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.1rem;
        padding-bottom: 1rem;
    }}
    .sb-brand {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 12px;
        border-radius: 8px;
        background-color: var(--vic-surface);
        border: 1px solid var(--vic-border);
        border-left: 3px solid var(--vic-accent-solid);
        margin-bottom: 10px;
        box-shadow: var(--vic-shadow);
    }}
    .sb-brand-title {{
        font-size: 0.84rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: var(--vic-text);
    }}
    .sb-brand-dot {{
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--vic-success-text);
    }}
    .sb-section {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--vic-text-muted);
        margin: 12px 0 4px 0;
    }}
    .sb-chip {{
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.74rem;
        padding: 5px 8px;
        border-radius: 6px;
        border: 1px solid var(--vic-border);
        background-color: var(--vic-surface);
        color: var(--vic-text-muted);
        margin-top: 4px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }}
    .sb-footer {{
        margin-top: 18px;
        padding-top: 10px;
        border-top: 1px solid var(--vic-border);
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.70rem;
        color: var(--vic-text-muted);
        text-align: center;
    }}
    .cmd-header {{
        background: linear-gradient(
            135deg,
            var(--vic-surface) 0%,
            color-mix(in srgb, var(--vic-accent-solid) 8%, var(--vic-surface)) 100%
        );
        color: var(--vic-text);
        border: 1px solid var(--vic-border);
        border-radius: 12px;
        padding: 13px 18px;
        margin-bottom: 12px;
        box-shadow: var(--vic-shadow);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
    }}
    .cmd-brand-wrap {{
        display: flex;
        align-items: center;
        gap: 12px;
    }}
    .cmd-logo {{
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, var(--vic-accent-solid), var(--vic-accent));
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        flex-shrink: 0;
        box-shadow: 0 2px 8px color-mix(in srgb, var(--vic-accent-solid) 32%, transparent);
    }}
    .cmd-title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 1.24rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        line-height: 1.15;
        color: var(--vic-text);
        margin: 0;
    }}
    .cmd-title-accent {{
        color: var(--vic-accent);
    }}
    .cmd-subtitle {{
        font-size: 0.78rem;
        color: var(--vic-text-muted);
        margin-top: 2px;
        letter-spacing: 0.01em;
    }}
    .cmd-pills {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
    }}
    .pill {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 999px;
        border: 1px solid var(--vic-border);
        background-color: var(--vic-surface-alt);
        color: var(--vic-text);
        white-space: nowrap;
    }}
    .pill-green {{
        border-color: var(--vic-success-border);
        color: var(--vic-success-text);
        background-color: var(--vic-success-bg);
    }}
    .pill-cyan {{
        border-color: var(--vic-info-border);
        color: var(--vic-info-text);
        background-color: var(--vic-info-bg);
    }}
    .pill-amber {{
        border-color: var(--vic-warn-border);
        color: var(--vic-warn-text);
        background-color: var(--vic-warn-bg);
    }}
    .pill-red {{
        border-color: var(--vic-error-border);
        color: var(--vic-error-text);
        background-color: var(--vic-error-bg);
    }}
    .proc-status-bar {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.78rem;
        line-height: 1.2;
        height: 42px;
        display: flex;
        align-items: center;
        white-space: nowrap;
        overflow-x: auto;
        background-color: var(--vic-surface);
        border: 1px solid var(--vic-border);
        border-left: 4px solid var(--vic-success-text);
        border-radius: 6px;
        padding: 0 14px;
        margin: 4px 0 10px 0;
        color: var(--vic-text);
        box-shadow: var(--vic-shadow);
    }}
    [data-testid="stCustomComponentV1"], iframe[title*="live_camera_stream"] {{
        opacity: 1 !important;
        transition: none !important;
    }}
    .zone-item-card {{
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 6px 10px;
        border-radius: 6px;
        background-color: var(--vic-surface);
        color: var(--vic-text);
        margin-top: 6px;
        margin-bottom: 4px;
        font-size: 0.80rem;
        box-shadow: var(--vic-shadow);
    }}
    .chat-answer-card {{
        background-color: var(--vic-surface);
        color: var(--vic-text);
        border: 1px solid var(--vic-border);
        border-left: 4px solid var(--vic-accent-solid);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0 12px 0;
        box-shadow: var(--vic-shadow);
    }}
    div[data-testid="stMetric"] {{
        background-color: var(--vic-surface);
        color: var(--vic-text);
        border: 1px solid var(--vic-border);
        border-top: 3px solid var(--vic-accent-solid);
        border-radius: 8px;
        padding: 12px 14px;
        box-shadow: var(--vic-shadow);
    }}
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {{
        color: var(--vic-text-muted);
    }}
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: var(--vic-text);
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background-color: var(--vic-surface);
        padding: 6px;
        border-radius: 8px;
        border: 1px solid var(--vic-border);
        box-shadow: var(--vic-shadow);
        overflow-x: auto;
    }}
    .stTabs [data-baseweb="tab"] {{
        font-weight: 600;
        font-size: 0.90rem;
        color: var(--vic-text-muted);
        border-radius: 6px;
        padding: 8px 14px;
        white-space: nowrap;
        border: 1px solid transparent;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        background-color: var(--vic-surface-hover);
        color: var(--vic-text);
    }}
    .stTabs [aria-selected="true"] {{
        background-color: var(--vic-info-bg) !important;
        color: var(--vic-info-text) !important;
        border: 1px solid var(--vic-info-border) !important;
    }}
    .cmd-footer {{
        margin-top: 32px;
        padding-top: 14px;
        border-top: 1px solid color-mix(in srgb, currentColor 18%, transparent);
        text-align: center;
        font-family: Georgia, "Times New Roman", serif;
        font-size: 0.80rem;
        line-height: 1.55;
        color: inherit;
        opacity: 0.74;
        letter-spacing: 0.02em;
    }}
    @keyframes vic-chat-dance {{
        0%, 58%, 100% {{
            transform: translateY(0) rotate(0deg) scale(1);
        }}
        66% {{
            transform: translateY(-6px) rotate(-9deg) scale(1.06);
        }}
        73% {{
            transform: translateY(-2px) rotate(9deg) scale(1.06);
        }}
        80% {{
            transform: translateY(-5px) rotate(-6deg) scale(1.04);
        }}
        87% {{
            transform: translateY(0) rotate(0deg) scale(1);
        }}
    }}
    .st-key-vic_chat_fab {{
        position: fixed;
        right: 24px;
        bottom: 24px;
        z-index: 99999;
        width: auto !important;
    }}
    .st-key-vic_chat_fab [data-testid="stPopover"],
    .st-key-vic_chat_fab [data-testid="stButton"] {{
        width: auto !important;
    }}
    .st-key-vic_chat_fab button {{
        width: 58px !important;
        height: 58px !important;
        min-height: 58px !important;
        border-radius: 50% !important;
        padding: 0 !important;
        gap: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        border: 2px solid #FFFFFF !important;
        background: linear-gradient(135deg, #00F5D4 0%, #00BBF9 52%, #F15BB5 100%) !important;
        color: #FFFFFF !important;
        box-shadow:
            0 10px 28px rgba(0, 0, 0, 0.42),
            0 0 24px rgba(0, 245, 212, 0.45),
            0 0 12px rgba(241, 91, 181, 0.30) !important;
        animation: vic-chat-dance 3.2s ease-in-out infinite;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }}
    .st-key-vic_chat_fab button [data-testid="stMarkdownContainer"] {{
        display: none !important;
    }}
    .st-key-vic_chat_fab button span,
    .st-key-vic_chat_fab button [data-testid="stIconMaterial"] {{
        font-size: 1.65rem !important;
        color: #FFFFFF !important;
        margin: 0 !important;
    }}
    .st-key-vic_chat_fab [data-testid="stPopover"] > button:hover,
    .st-key-vic_chat_fab button:hover {{
        animation-play-state: paused;
        transform: translateY(-4px) scale(1.08);
        box-shadow:
            0 14px 34px rgba(0, 0, 0, 0.50),
            0 0 30px rgba(0, 187, 249, 0.55),
            0 0 18px rgba(241, 91, 181, 0.45) !important;
    }}
    .st-key-vic_chat_dock ~ .st-key-vic_chat_fab button {{
        animation: none !important;
        box-shadow:
            0 10px 26px rgba(0, 0, 0, 0.44),
            0 0 28px rgba(0, 187, 249, 0.55) !important;
    }}
    .st-key-vic_chat_dock {{
        position: fixed;
        right: 24px;
        bottom: 92px;
        z-index: 99999;
        width: min(352px, 90vw) !important;
        max-width: 352px !important;
        max-height: calc(100vh - 114px);
        border: 2px solid transparent;
        border-radius: 22px;
        padding: 14px 13px 11px 13px;
        background:
            radial-gradient(circle at 88% 10%, rgba(241, 91, 181, 0.20) 0%, transparent 44%),
            radial-gradient(circle at 12% 90%, rgba(0, 245, 212, 0.18) 0%, transparent 46%),
            linear-gradient(180deg, var(--vic-chat-surface) 0%, var(--vic-chat-bg) 100%),
            linear-gradient(135deg, var(--vic-chat-teal) 0%, var(--vic-chat-accent) 48%, var(--vic-chat-coral) 100%);
        background-origin: padding-box, padding-box, padding-box, border-box;
        background-clip: padding-box, padding-box, padding-box, border-box;
        color: var(--vic-chat-text);
        box-shadow:
            0 24px 62px rgba(0, 0, 0, 0.55),
            0 0 34px rgba(0, 187, 249, 0.20);
        overflow: visible;
    }}
    .st-key-vic_chat_fullscreen {{
        position: fixed;
        inset: 16px;
        z-index: 1000050;
        border: 2px solid transparent;
        border-radius: 22px;
        padding: 18px 24px;
        background:
            radial-gradient(circle at 88% 10%, rgba(241, 91, 181, 0.18) 0%, transparent 42%),
            radial-gradient(circle at 12% 90%, rgba(0, 245, 212, 0.16) 0%, transparent 45%),
            linear-gradient(180deg, var(--vic-chat-surface) 0%, var(--vic-chat-bg) 100%),
            linear-gradient(135deg, var(--vic-chat-teal) 0%, var(--vic-chat-accent) 50%, var(--vic-chat-coral) 100%);
        background-origin: padding-box, padding-box, padding-box, border-box;
        background-clip: padding-box, padding-box, padding-box, border-box;
        color: var(--vic-chat-text);
        box-shadow:
            0 28px 80px rgba(0, 0, 0, 0.70),
            0 0 42px rgba(155, 93, 229, 0.22);
        overflow-y: auto;
    }}
    .vic-holo-orb {{
        position: absolute;
        top: -28px;
        left: 16px;
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: linear-gradient(135deg, #00F5D4 0%, #00BBF9 50%, #F15BB5 100%);
        color: #FFFFFF;
        border: 2px solid #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        font-weight: 800;
        box-shadow: 0 6px 20px rgba(0, 245, 212, 0.55);
        z-index: 2;
        pointer-events: none;
    }}
    .vic-holo-header {{
        display: flex;
        align-items: center;
        gap: 9px;
        padding-left: 2px;
        margin-bottom: 4px;
    }}
    .vic-holo-title {{
        font-size: 0.92rem;
        font-weight: 800;
        background: linear-gradient(135deg, var(--vic-chat-teal), var(--vic-chat-accent), var(--vic-chat-coral));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: 0.01em;
    }}
    .vic-holo-sub {{
        font-size: 0.70rem;
        color: var(--vic-chat-muted);
    }}
    .vic-holo-ribbon {{
        height: 3px;
        width: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, var(--vic-chat-teal), var(--vic-chat-accent), var(--vic-chat-violet), var(--vic-chat-coral));
        margin: 4px 0 8px 0;
        opacity: 0.95;
    }}
    .vic-holo-rail-badge {{
        padding: 10px 12px;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(0, 245, 212, 0.14), rgba(0, 187, 249, 0.14), rgba(241, 91, 181, 0.14));
        border: 1px solid var(--vic-chat-border);
        margin-bottom: 10px;
    }}
    .st-key-vic_chat_dock [data-testid="stChatMessage"],
    .st-key-vic_chat_fullscreen [data-testid="stChatMessage"] {{
        background-color: var(--vic-chat-bot-bg);
        border: 1px solid var(--vic-chat-border);
        border-radius: 14px;
        color: var(--vic-chat-text);
        padding: 8px 10px;
        margin-bottom: 6px;
        font-size: 0.82rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.14);
    }}
    .st-key-vic_chat_dock [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
    .st-key-vic_chat_fullscreen [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background: linear-gradient(135deg, var(--vic-chat-accent), var(--vic-chat-violet));
        border-color: transparent;
        color: #FFFFFF;
    }}
    .st-key-vic_chat_dock [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
    .st-key-vic_chat_fullscreen [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p {{
        color: #FFFFFF !important;
    }}
    /* Distinct multi-color gradient pill options inside chatbot greeting */
    .st-key-pop_opt_0 button,
    .st-key-fs_opt_0 button {{
        background: rgba(0, 245, 212, 0.14) !important;
        border-color: var(--vic-chat-teal) !important;
        color: var(--vic-chat-teal) !important;
    }}
    .st-key-pop_opt_1 button,
    .st-key-fs_opt_1 button {{
        background: rgba(0, 187, 249, 0.14) !important;
        border-color: var(--vic-chat-accent) !important;
        color: var(--vic-chat-accent) !important;
    }}
    .st-key-pop_opt_2 button,
    .st-key-fs_opt_2 button {{
        background: rgba(155, 93, 229, 0.16) !important;
        border-color: var(--vic-chat-violet) !important;
        color: var(--vic-chat-violet) !important;
    }}
    .st-key-pop_opt_3 button,
    .st-key-fs_opt_3 button {{
        background: rgba(241, 91, 181, 0.14) !important;
        border-color: var(--vic-chat-coral) !important;
        color: var(--vic-chat-coral) !important;
    }}
    .st-key-vic_chat_dock [data-testid="stChatMessage"] button,
    .st-key-vic_chat_fullscreen [data-testid="stChatMessage"] button {{
        padding: 5px 10px !important;
        min-height: 29px !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        line-height: 1.25 !important;
        border-radius: 10px !important;
    }}
    .st-key-vic_chat_dock button,
    .st-key-vic_chat_fullscreen button {{
        border-color: var(--vic-chat-border) !important;
        color: var(--vic-chat-text) !important;
        border-radius: 10px !important;
    }}
    .st-key-vic_chat_dock button:hover,
    .st-key-vic_chat_fullscreen button:hover {{
        border-color: var(--vic-chat-teal) !important;
        transform: translateY(-1px);
    }}
    @media (max-width: 960px) {{
        .cmd-title {{
            font-size: 1.06rem;
        }}
        .pill {{
            font-size: 0.70rem;
            padding: 3px 8px;
        }}
        .st-key-vic_chat_fab {{
            right: 16px;
            bottom: 16px;
        }}
        .st-key-vic_chat_dock {{
            right: 16px;
            bottom: 84px;
        }}
    }}
</style>
"""


st.markdown(_build_command_center_css(_resolve_ui_theme()), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Services & Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def _get_services(_cache_rev: int = 3) -> Tuple[Settings, TrafficRepository, TrafficAnalyticsService, TrafficChatbot, TrafficPipeline]:
    _ = _cache_rev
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
        "live_use_host_opencv": False,
        "live_device_camera_enabled": False,
        "live_cam_index": 0,
        "live_ip_url": "",
        "live_max_frames": 300,
        "live_connected": False,
        "live_status_msg": "Not connected",
        "live_preview_frame": None,
        "live_preview_meta": None,
        "live_capture_nonce": 0,
        "live_ack_seq": 0,
        "live_annotated_b64": "",
        "live_last_stats": None,
        "live_last_annotated_bgr": None,
        "live_processor": None,
        "live_run_requested": False,
        "live_monitoring_active": False,
        "live_stop_requested": False,
        "completed_live_run": None,
        "chat_preset_q": "",
        "chat_last_response": None,
        "chat_client_uid": secrets.token_hex(6),
        "chat_threads": ["chat_1"],
        "chat_active_thread": "chat_1",
        "chat_thread_seq": 1,
        "chat_use_llm": True,
        "chat_open": False,
        "chat_fullscreen": False,
        "chat_stream_pending": False,
        "chat_histories": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if st.session_state.get("live_cam_type") not in ("Local Camera", "IP Webcam"):
        st.session_state["live_cam_type"] = "Local Camera"
    if st.session_state.get("canvas_tool_mode") not in ("draw", "parking_zone"):
        st.session_state["canvas_tool_mode"] = "draw"


def _reset_counting_line() -> None:
    reset_line_state(st.session_state)


_CROSSING_RADIO_LABELS = {
    "a_to_b": "⤵️ Inbound (Across)",
    "b_to_a": "⤴️ Outbound (Across)",
}


def _describe_crossing_arrow(direction_key: str) -> str:
    """Describe the perpendicular green arrow crossing across the barrier line unambiguously."""
    cur_a, cur_b = st.session_state.get("scene_line_current", ((0.05, 0.58), (0.95, 0.58)))
    dx = float(cur_b[0]) - float(cur_a[0])
    dy = float(cur_b[1]) - float(cur_a[1])
    length = math.hypot(dx, dy)
    if length < 1e-6:
        nx, ny = 0.0, 1.0
    else:
        nx, ny = -dy / length, dx / length
    vx, vy = (nx, ny) if direction_key == "a_to_b" else (-nx, -ny)

    if abs(vy) >= 2.0 * abs(vx):
        return "⬇️ Cross Down" if vy > 0 else "⬆️ Cross Up"
    if abs(vx) >= 2.0 * abs(vy):
        return "➡️ Cross Right" if vx > 0 else "⬅️ Cross Left"
    if vy > 0 and vx > 0:
        return "↘️ Cross Down-Right"
    if vy > 0 and vx < 0:
        return "↙️ Cross Down-Left"
    if vy < 0 and vx > 0:
        return "↗️ Cross Up-Right"
    return "↖️ Cross Up-Left"


def _queue_video_run() -> None:
    if not st.session_state.get("video_processing_active"):
        st.session_state["video_run_requested"] = True


def _queue_live_run() -> None:
    if not st.session_state.get("live_monitoring_active"):
        st.session_state["live_device_camera_enabled"] = True
        st.session_state["live_run_requested"] = True
        st.session_state["live_monitoring_active"] = True
        st.session_state["live_stop_requested"] = False
        st.session_state["completed_live_run"] = None
        st.session_state["live_annotated_b64"] = ""
        st.session_state["live_last_stats"] = None
        st.session_state["live_last_annotated_bgr"] = None


def _request_live_stop() -> None:
    st.session_state["live_stop_requested"] = True
    st.session_state["live_monitoring_active"] = False
    st.session_state["live_run_requested"] = False
    st.session_state["live_device_camera_enabled"] = False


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

    zones_count = len(st.session_state.get("scene_parking_zones") or [])
    st.caption(
        f"🚗 {len(preview_dets)} vehicle(s) detected  •  🅿️ {zones_count} parking bay(s)"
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
if (
    st.session_state.get("operating_mode") != "LIVE CAMERA MODE"
    or st.session_state.get("live_cam_type") != "Local Camera"
    or st.session_state.get("live_use_host_opencv")
) and st.session_state.get("live_processor") is not None:
    st.session_state["live_processor"].finish(status="stopped")
    st.session_state["live_processor"] = None
    st.session_state["live_monitoring_active"] = False
    st.session_state["live_stop_requested"] = False
ollama_ok, ollama_label = _check_ollama_status(settings.ollama_base_url, settings.ollama_model)

# ---------------------------------------------------------------------------
# Sidebar: Structured Professional Command Rail
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
<div class="sb-brand" title="Choose video or camera input and switch between saved analysis runs.">
  <span class="sb-brand-title">🚦 VIC · Control Panel</span>
  <span class="sb-brand-dot">● READY</span>
</div>
""",
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="sb-section">🎛️ Mode</div>', unsafe_allow_html=True)
operating_mode = st.sidebar.radio(
    "Operating Mode",
    options=["VIDEO MODE", "LIVE CAMERA MODE"],
    format_func=lambda m: "🎬 Recorded Video" if m == "VIDEO MODE" else "📡 Live Camera",
    key="operating_mode",
    horizontal=True,
    label_visibility="collapsed",
    help="Choose Recorded Video to analyze an MP4/AVI/MOV file, or Live Camera to monitor a live feed.",
)

selected_video_path: Optional[str] = None
if operating_mode != "LIVE CAMERA MODE":
    st.session_state["live_device_camera_enabled"] = False

if operating_mode == "VIDEO MODE":
    default_samples = [
        p
        for p in ("data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4",)
        if Path(p).exists()
    ]
    st.sidebar.markdown('<div class="sb-section">📂 Video File</div>', unsafe_allow_html=True)
    video_input_method = st.sidebar.selectbox(
        "Video Source",
        options=["Select Local Path", "Upload Video"],
        format_func=lambda v: "📁 Choose Local File" if v == "Select Local Path" else "📤 Upload Video",
        label_visibility="collapsed",
        help="Pick a video file path on disk or upload a traffic recording.",
    )
    if video_input_method == "Select Local Path":
        default_val = default_samples[0] if default_samples else ""
        selected_video_path = st.sidebar.text_input(
            "Video or Frame Dir Path",
            value=default_val,
            placeholder="/path/to/video.mp4",
            label_visibility="collapsed",
            help="Enter the local path to an MP4 video or UA-DETRAC image sequence folder.",
        )
    else:
        uploaded = st.sidebar.file_uploader(
            "Upload MP4 / AVI / MOV",
            type=["mp4", "avi", "mov"],
            label_visibility="collapsed",
            help="Upload a traffic video (MP4, AVI, or MOV) to preview and analyze.",
        )
        if uploaded is not None:
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)
            dest = upload_dir / uploaded.name
            upload_sig = (uploaded.name, getattr(uploaded, "size", None))
            if st.session_state.get("last_uploaded_sig") != upload_sig or not dest.exists():
                dest.write_bytes(uploaded.getvalue())
                st.session_state["last_uploaded_sig"] = upload_sig
            selected_video_path = str(dest)

    if selected_video_path:
        src_ok = Path(selected_video_path).exists()
        st.sidebar.markdown(
            f'<div class="sb-chip">{"✅" if src_ok else "⚠️"} {Path(selected_video_path).name}</div>',
            unsafe_allow_html=True,
        )
    sync_video_source_line(st.session_state, selected_video_path)
else:
    st.sidebar.markdown('<div class="sb-section">📡 Live Camera</div>', unsafe_allow_html=True)
    cam_type = st.sidebar.selectbox(
        "Camera Source Type",
        options=["Local Camera", "IP Webcam"],
        format_func=lambda c: (
            "📱 This Device Camera (Phone / Tab / PC)"
            if c == "Local Camera"
            else "📹 CCTV / IP Stream (RTSP / HTTP)"
        ),
        key="live_cam_type",
        label_visibility="collapsed",
        help="Use your phone/tablet/laptop camera directly, or connect an external CCTV/IP camera URL.",
    )
    if cam_type == "Local Camera":
        with st.sidebar.popover(
            "Stream Options",
            icon=":material/tune:",
            width="stretch",
            help="Adjust automatic frame limit or switch to host PC OpenCV webcam capture.",
        ):
            use_host = st.checkbox(
                "Use Host OpenCV Index (Local PC only)",
                key="live_use_host_opencv",
                help="Leave unchecked for mobile/tablet/Cloud browsers. Enable only for a USB camera plugged directly into this host.",
            )
            if use_host:
                st.number_input(
                    "Camera Device Index",
                    min_value=0,
                    max_value=8,
                    step=1,
                    key="live_cam_index",
                    help="Hardware webcam index on this computer (0 = default camera).",
                )
            st.number_input(
                "Live Frame Cap (0 = continuous until Stop)",
                min_value=0,
                max_value=50000,
                step=50,
                key="live_max_frames",
                help="Auto-stop after this many frames (0 keeps running until you press Stop).",
            )

        if st.session_state["live_use_host_opencv"]:
            if st.sidebar.button(
                "Test Connection",
                icon=":material/sensors:",
                width="stretch",
                help="Connect to the host webcam and grab a setup frame.",
            ):
                ok, msg, frame, meta = probe_live_camera_connection(
                    mode="local_camera",
                    camera_index=int(st.session_state["live_cam_index"]),
                    stream_url="",
                    default_fps=settings.video_default_fps,
                )
                st.session_state["live_connected"] = ok
                st.session_state["live_status_msg"] = msg
                st.session_state["live_preview_frame"] = frame
                st.session_state["live_preview_meta"] = meta
        else:
            cam_btn_col1, cam_btn_col2 = st.sidebar.columns(2)
            if cam_btn_col1.button(
                "Connect / Grab",
                icon=":material/videocam:",
                width="stretch",
                help="Turn on this device camera and grab a setup frame.",
            ):
                st.session_state["live_device_camera_enabled"] = True
                st.session_state["live_capture_nonce"] = int(st.session_state.get("live_capture_nonce", 0)) + 1
            if cam_btn_col2.button(
                "Camera Off",
                icon=":material/videocam_off:",
                width="stretch",
                disabled=not bool(st.session_state.get("live_device_camera_enabled")),
                help="Turn off device camera hardware tracks immediately.",
            ):
                st.session_state["live_device_camera_enabled"] = False
                st.session_state["live_connected"] = False
                st.session_state["live_status_msg"] = "Camera turned off"
    else:
        st.sidebar.text_input(
            "Stream URL (RTSP / HTTP / MJPEG)",
            key="live_ip_url",
            type="password",
            placeholder="rtsp://user:pass@192.168.1.50:554/stream1",
            help="Paste your CCTV RTSP link or phone IP Webcam HTTP/MJPEG URL. Credentials stay hidden.",
        )
        if st.session_state["live_ip_url"]:
            st.sidebar.markdown(
                f'<div class="sb-chip">🔗 {sanitize_stream_url(st.session_state["live_ip_url"])}</div>',
                unsafe_allow_html=True,
            )

        col_c1, col_c2 = st.sidebar.columns([1.2, 1.0])
        if col_c1.button(
            "Test Connection",
            icon=":material/sensors:",
            width="stretch",
            help="Verify connection and grab a preview frame from the IP camera.",
        ):
            ok, msg, frame, meta = probe_live_camera_connection(
                mode="ip_camera",
                camera_index=0,
                stream_url=str(st.session_state["live_ip_url"]),
                default_fps=settings.video_default_fps,
            )
            st.session_state["live_connected"] = ok
            st.session_state["live_status_msg"] = msg
            st.session_state["live_preview_frame"] = frame
            st.session_state["live_preview_meta"] = meta
        with col_c2.popover(
            "Cap",
            icon=":material/tune:",
            width="stretch",
            help="Set an automatic frame limit for this IP camera stream.",
        ):
            st.number_input(
                "Live Frame Cap (0 = continuous until Stop)",
                min_value=0,
                max_value=50000,
                step=50,
                key="live_max_frames",
                help="Auto-stop after this many frames (0 keeps running until you press Stop).",
            )

    if st.session_state["live_connected"]:
        st.sidebar.success(f"✅ {st.session_state['live_status_msg']}")
    elif st.session_state["live_status_msg"] != "Not connected":
        st.sidebar.warning(f"⚠️ {st.session_state['live_status_msg']}")

st.sidebar.markdown('<div class="sb-section">🗂️ Saved Runs</div>', unsafe_allow_html=True)
sessions = analytics_svc.list_sessions_summary()
if sessions:
    labels = {
        s["session_id"]: (
            f"#{s['session_id']} · {s['session_name']} · "
            f"{'✅' if s['status'] == 'completed' else '⏸️'} {s['processed_frames']}f"
        )
        for s in sessions
    }
    session_map = {s["session_id"]: s for s in sessions}
    session_ids = list(labels.keys())
    default_idx = 0
    if st.session_state.get("active_session_id") in session_ids:
        default_idx = session_ids.index(st.session_state["active_session_id"])
    chosen_id = st.sidebar.selectbox(
        "Inspect Historical Session (DB Only)",
        options=session_ids,
        index=default_idx,
        format_func=lambda sid: labels[sid],
        label_visibility="collapsed",
        help="Switch to any saved traffic run to inspect its summary, logs, and AI Q&A.",
    )
    st.session_state["active_session_id"] = chosen_id
    sel_meta = session_map.get(chosen_id)
    if sel_meta:
        with st.sidebar.popover(
            "Run Details",
            icon=":material/info:",
            width="stretch",
            help="View stored dates, frame count, and settings for this saved run.",
        ):
            st.json(sel_meta)
else:
    st.sidebar.caption("— No sessions recorded —")

active_sid = st.session_state.get("active_session_id")

# ---------------------------------------------------------------------------
# Clean Executive Title Header + Engine Specs Popover
# ---------------------------------------------------------------------------
run_pill_text = f"Run #{active_sid}" if active_sid is not None else "No Saved Run"
llm_pill_cls = "pill-green" if ollama_ok else "pill-amber"
llm_pill_text = "🤖 AI Ready" if ollama_ok else "⚡ DB Answers"
live_badge = (
    '<span class="pill pill-red">🔴 LIVE</span>'
    if st.session_state["live_monitoring_active"]
    else ""
)

hdr_main, hdr_pop = st.columns([6.3, 0.9], gap="small", vertical_alignment="center")
with hdr_main:
    st.markdown(
        f"""
<div class="cmd-header">
  <div class="cmd-brand-wrap">
    <div class="cmd-logo" title="Vehicle Intelligence Command Center">🛰️</div>
    <div>
      <div class="cmd-title">Vehicle Intelligence <span class="cmd-title-accent">Command Center</span></div>
      <div class="cmd-subtitle">Real-Time Vehicle Detection · Tracking · Conversational Traffic Analytics</div>
    </div>
  </div>
  <div class="cmd-pills">
    <span class="pill pill-cyan">🗂️ {run_pill_text}</span>
    <span class="pill {llm_pill_cls}">{llm_pill_text}</span>
    {live_badge}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
with hdr_pop:
    with st.popover(
        "Specs",
        icon=":material/tune:",
        width="stretch",
        help="Inspect the active AI detector, tracker, database engine, and current threshold settings.",
    ):
        st.markdown(
            f"- 🎯 `DETECTOR: {Path(settings.detector_model_path).name}`\n"
            "- 🧭 `TRACKER: BYTETRACK`\n"
            "- 🗄️ `DB: SQLITE WAL`\n"
            f"- 🎯 `Conf: {st.session_state['scene_conf']:.2f}`\n"
            f"- ⏱️ `Dwell: {st.session_state['scene_park_thresh']:.1f}s`"
        )

# ---------------------------------------------------------------------------
# Main 3-Tab Navigation (Chatbot lives in the floating Ask AI launcher below)
# ---------------------------------------------------------------------------
tab_setup, tab_analytics, tab_events = st.tabs(
    ["🛣️ Road Setup", "📊 Traffic Summary", "📋 Vehicle Logs"]
)

# ===========================================================================
# TAB 1 — ROAD SETUP (Spacious Top Toolbar + Centered Viewport)
# ===========================================================================
with tab_setup:
    with st.container(border=True):
        tb_tool, tb_dir, tb_zones, tb_cfg, tb_reset, tb_help = st.columns(
            [2.05, 2.25, 1.35, 1.35, 1.15, 0.55],
            gap="small",
            vertical_alignment="center",
        )
        tb_tool.radio(
            "Canvas Interaction Mode",
            options=["draw", "parking_zone"],
            format_func=lambda m: ("╱ Count Line" if m == "draw" else "▢ Park Bay"),
            key="canvas_tool_mode",
            horizontal=True,
            label_visibility="collapsed",
            help="Choose 'Count Line' to draw or drag the barrier across traffic, or 'Park Bay' to draw/resize parking rectangles.",
        )

        active_dir_desc = _describe_crossing_arrow(str(st.session_state["scene_direction"]))
        tb_dir.radio(
            "Active Flow Direction to Count",
            options=["a_to_b", "b_to_a"],
            format_func=lambda d: _CROSSING_RADIO_LABELS[d],
            key="scene_direction",
            horizontal=True,
            label_visibility="collapsed",
            help=f"Select which crossing direction adds to the vehicle count. Active green arrow: {active_dir_desc}.",
        )

        pz_list = list(st.session_state.get("scene_parking_zones") or [])
        pz_sel = st.session_state.get("scene_selected_zone_id")
        with tb_zones.popover(
            f"Parking ({len(pz_list)})",
            icon=":material/local_parking:",
            width="stretch",
            help="Manage drawn parking bays: select, rename, or delete parking monitoring zones.",
        ):
            st.caption("▢ Switch to **Park Bay** in the toolbar → drag a rectangle on the road view.")
            col_pz1, col_pz2 = st.columns(2)
            if col_pz1.button(
                "Delete",
                icon=":material/delete:",
                disabled=(pz_sel is None),
                width="stretch",
                help="Delete the currently selected parking bay.",
            ):
                if pz_sel and delete_parking_zone(st.session_state, pz_sel, bump_epoch=True):
                    st.rerun()
            if col_pz2.button(
                "Clear All Zones",
                icon=":material/clear_all:",
                disabled=(len(pz_list) == 0),
                width="stretch",
                help="Remove all parking bays from this road setup.",
            ):
                clear_parking_zones(st.session_state, bump_epoch=True)
                st.rerun()

            if pz_list:
                for z in pz_list:
                    zid = str(z["id"])
                    zcolor = str(z.get("color", "#f59e0b"))
                    is_sel = zid == pz_sel
                    border_style = f"2px solid {zcolor}" if is_sel else "1px solid var(--vic-border)"
                    st.markdown(
                        f"<div class='zone-item-card' style='border:{border_style};'>"
                        f"<span style='width:10px;height:10px;border-radius:2px;background:{zcolor};"
                        f"display:inline-block;flex-shrink:0;'></span>"
                        f"<span><b>{z['name']}</b> "
                        f"({z['x1']:.2f},{z['y1']:.2f})→({z['x2']:.2f},{z['y2']:.2f})"
                        f"{' ★' if is_sel else ''}</span></div>",
                        unsafe_allow_html=True,
                    )
                    c_name, c_sel, c_del = st.columns([2.2, 0.8, 0.8])
                    new_zname = c_name.text_input(
                        f"Rename {zid}",
                        value=str(z["name"]),
                        key=f"pz_name_{zid}",
                        label_visibility="collapsed",
                        help="Type a custom name for this parking bay.",
                    )
                    if new_zname.strip() and new_zname.strip() != str(z["name"]):
                        if rename_parking_zone(st.session_state, zid, new_zname.strip(), bump_epoch=True):
                            st.rerun()
                    if c_sel.button("🎯", key=f"pz_sel_{zid}", help="Highlight and select this bay", width="stretch"):
                        st.session_state["scene_selected_zone_id"] = zid
                        st.session_state["scene_line_epoch"] = int(st.session_state.get("scene_line_epoch", 0)) + 1
                        st.rerun()
                    if c_del.button("🗑️", key=f"pz_del_{zid}", help="Delete this bay", width="stretch"):
                        delete_parking_zone(st.session_state, zid, bump_epoch=True)
                        st.rerun()
            else:
                st.caption("No parking bays added yet.")

        with tb_cfg.popover(
            "AI Settings",
            icon=":material/tune:",
            width="stretch",
            help="Adjust AI detection certainty, parked wait time, movement tolerance, and frame limit.",
        ):
            st.slider(
                "AI Detection Certainty",
                0.15,
                0.85,
                step=0.05,
                key="scene_conf",
                help="Higher = stricter vehicle matching (fewer false detections). Lower = catches smaller or distant vehicles.",
            )
            st.slider(
                "Parked Wait Time (sec)",
                1.0,
                30.0,
                step=0.5,
                key="scene_park_thresh",
                help="How long a vehicle must stay stationary inside a parking bay before triggering a Parked alert.",
            )
            st.slider(
                "Movement Tolerance (px)",
                4.0,
                30.0,
                step=1.0,
                key="scene_park_radius",
                help="Allowed pixel jitter while a stationary vehicle is still treated as parked.",
            )
            if operating_mode == "VIDEO MODE":
                st.number_input(
                    "🎞️ Max Frames (0 = Full Video)",
                    min_value=0,
                    max_value=50000,
                    step=25,
                    key="scene_max_frames",
                    help="Stop early after this many frames (leave at 0 to process the complete video).",
                )

        tb_reset.button(
            "Reset Line",
            icon=":material/restart_alt:",
            on_click=_reset_counting_line,
            width="stretch",
            help="Restore the counting line to its default position across the road.",
        )

        with tb_help.popover(
            "",
            icon=":material/help_outline:",
            help="Quick visual guide: how to draw counting lines and parking bays",
            width="stretch",
        ):
            st.markdown(
                "- `╱` **Count Line:** Drag *across* road lanes; drag line body or `A`/`B` handles anytime.\n"
                "- `⊥` **Green Arrow:** Shows which crossing direction increments count.\n"
                "- `▢` **Park Bay:** Switch to `▢ Park Bay`, then drag rectangles over bays.\n"
                f"- 📏 **Line Coordinates:** `A({st.session_state['scene_line_ax']:.2f}, {st.session_state['scene_line_ay']:.2f})` → "
                f"`B({st.session_state['scene_line_bx']:.2f}, {st.session_state['scene_line_by']:.2f})`"
            )

    _, col_prev, _ = st.columns([0.03, 1.0, 0.03])
    with col_prev:
        scene_cfg = _build_scene_config()

        if operating_mode == "VIDEO MODE":
            current_sig = _current_config_signature(selected_video_path)
            completed_run = st.session_state.get("completed_video_run")
            run_requested = bool(st.session_state.get("video_run_requested"))

            if run_requested and not st.session_state["video_processing_active"]:
                st.session_state["video_run_requested"] = False
                if not selected_video_path or not Path(selected_video_path).exists():
                    st.error("Select a valid video source in the sidebar.")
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
                        f"⚙️ `{Path(selected_video_path).name}`  •  "
                        f"`{_describe_crossing_arrow(scene_cfg.counting_direction)}`  •  "
                        f"🎯 `{scene_cfg.detector_confidence:.2f}`  •  "
                        f"⏱️ `{scene_cfg.parking_threshold_sec:.1f}s`"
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
                                caption=f"🎞️ {frame_idx}" + (f"/{total_f}" if total_f > 0 else ""),
                                width="stretch",
                            )
                            pct = (100.0 * frame_idx / total_f) if total_f > 0 else 0.0
                            processing_status_slot.markdown(
                                f"""
                                <div class="proc-status-bar">
                                  <b>▶ PROCESSING</b> &nbsp;•&nbsp;
                                  🎞️ {frame_idx}{f'/{total_f}' if total_f > 0 else ''} ({pct:.1f}%) &nbsp;•&nbsp;
                                  ⚡ {stats.get('processing_fps', 0.0):.1f} FPS &nbsp;•&nbsp;
                                  🚗 {stats.get('unique_vehicles', 0)} &nbsp;•&nbsp;
                                  ✓ {stats.get('selected_count', 0)}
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
                    f"✅ Session `#{completed_run['session_id']}`  •  "
                    f"📄 `{Path(a.get('video_path', '')).name}`  •  "
                    f"🧭 `{completed_run['direction_label']}`"
                )
                if completed_run.get("final_frame_jpeg") is not None:
                    st.image(
                        completed_run["final_frame_jpeg"],
                        caption=f"Final Frame · Session #{completed_run['session_id']}",
                        width="stretch",
                    )
                st.markdown(
                    f"""
                    <div class="proc-status-bar">
                      <b>✅ {completed_run['status']}</b> &nbsp;•&nbsp;
                      #{completed_run['session_id']} &nbsp;•&nbsp;
                      🎞️ {a.get('processed_frames', 0)}f &nbsp;•&nbsp;
                      ⚡ {completed_run['processing_fps']:.1f} FPS &nbsp;•&nbsp;
                      🚗 {a.get('total_vehicles_detected', 0)} &nbsp;•&nbsp;
                      ✓ {a.get('total_vehicles_passed', 0)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                vid_out = completed_run.get("annotated_video_path")
                if vid_out and Path(vid_out).exists():
                    st.markdown("**🎬 Processed Replay**")
                    st.video(_resolve_replay_video_source(vid_out), format="video/mp4")
                if st.button(
                    "Edit Road Setup",
                    icon=":material/edit:",
                    help="Return to the interactive road image to adjust the counting line or parking bays.",
                ):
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
                            f"📄 `{src_p.name}`  •  📐 `{preview_meta.width}x{preview_meta.height}`  •  "
                            f"🎞️ `{preview_meta.fps:.2f} fps`  •  `{_describe_crossing_arrow(scene_cfg.counting_direction)}`"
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
                    st.warning("Select or upload a video in the sidebar to preview.")

            btn_proc, btn_stop_vid = st.columns([3.2, 1])
            btn_proc.button(
                "Run Traffic Analysis",
                icon=":material/play_arrow:",
                type="primary",
                on_click=_queue_video_run,
                disabled=bool(st.session_state["video_processing_active"]),
                width="stretch",
                help="Start AI vehicle detection, tracking, directional counting, and parking detection using the setup above.",
            )
            if btn_stop_vid.button(
                "Stop",
                icon=":material/stop:",
                width="stretch",
                disabled=not bool(st.session_state["video_processing_active"]),
                help="Stop processing early and save all vehicles analyzed so far.",
            ):
                st.session_state["video_stop_requested"] = True

        else:
            # LIVE CAMERA MODE in the same preview container
            preview_caption_slot = st.empty()
            preview_media_slot = st.empty()
            processing_status_slot = st.empty()

            def _finalize_live_processor(status: str = "stopped") -> None:
                proc = st.session_state.get("live_processor")
                if proc is None:
                    return
                result = proc.finish(status=status)
                last_img = st.session_state.get("live_last_annotated_bgr")
                final_jpg = (
                    _encode_preview_jpeg(last_img, max_width=960, quality=85)
                    if last_img is not None
                    else None
                )
                durable_path = result.annotated_video_path
                if durable_path and Path(durable_path).exists() and result.analytics.get("processed_frames", 0) > 1:
                    _resolve_replay_video_source(durable_path)
                st.session_state["active_session_id"] = result.session_id
                st.session_state["last_snapshots"] = result.snapshot_paths
                st.session_state["completed_live_run"] = {
                    "session_id": result.session_id,
                    "annotated_video_path": durable_path,
                    "final_frame_jpeg": final_jpg,
                    "analytics": result.analytics,
                    "processing_fps": result.processing_fps,
                    "status": result.status.upper(),
                    "direction_label": _describe_crossing_arrow(scene_cfg.counting_direction),
                }
                st.session_state["live_processor"] = None
                st.session_state["live_monitoring_active"] = False
                st.session_state["live_run_requested"] = False
                st.session_state["live_stop_requested"] = False
                st.session_state["live_device_camera_enabled"] = False

            cam_choice = st.session_state["live_cam_type"]
            use_device_stream = (
                cam_choice == "Local Camera" and not bool(st.session_state.get("live_use_host_opencv"))
            )

            # Finalize active device-stream session immediately if Stop was clicked
            if st.session_state.get("live_stop_requested") and st.session_state.get("live_processor") is not None:
                _finalize_live_processor(status="stopped")
                st.rerun()

            preview_frame = st.session_state.get("live_preview_frame")
            preview_meta = st.session_state.get("live_preview_meta")
            completed_live = st.session_state.get("completed_live_run")
            live_run_requested = bool(st.session_state.get("live_run_requested"))

            if use_device_stream and completed_live is None:
                device_cam_on = bool(st.session_state.get("live_device_camera_enabled", False))
                stream_mode = (
                    "monitoring"
                    if st.session_state["live_monitoring_active"]
                    else ("preview" if device_cam_on else "idle")
                )
                if live_run_requested:
                    st.session_state["live_run_requested"] = False
                    device_cam_on = True
                    st.session_state["live_device_camera_enabled"] = True
                    commit_line_state(st.session_state)

                # Process any new frame from st.session_state BEFORE rendering UI/component
                # so status bar, annotated canvas, and Stop button stay 100% in sync with zero st.rerun() bounce.
                pending_payload = st.session_state.get("live_device_camera_comp")
                if isinstance(pending_payload, dict) and pending_payload.get("frame_b64"):
                    incoming_seq = int(pending_payload.get("seq") or 0)
                    last_ack = int(st.session_state.get("live_ack_seq", 0))
                    if incoming_seq > last_ack and stream_mode != "idle":
                        decoded = decode_base64_jpeg_bgr(str(pending_payload["frame_b64"]))
                        if decoded is not None:
                            dh, dw = decoded.shape[:2]
                            st.session_state["live_ack_seq"] = incoming_seq
                            if stream_mode == "preview":
                                st.session_state["live_preview_frame"] = decoded
                                st.session_state["live_preview_meta"] = VideoMetadata(
                                    source_path="device_camera",
                                    width=dw,
                                    height=dh,
                                    fps=15.0,
                                    total_frames=0,
                                    is_image_sequence=False,
                                )
                                st.session_state["live_connected"] = True
                                st.session_state["live_status_msg"] = f"Live device camera ready ({dw}x{dh})."
                                preview_frame = decoded
                                preview_meta = st.session_state["live_preview_meta"]
                            elif stream_mode == "monitoring":
                                proc = st.session_state.get("live_processor")
                                if proc is None:
                                    commit_line_state(st.session_state)
                                    scene_cfg = _build_scene_config()
                                    settings.detector_confidence = float(st.session_state["scene_conf"])
                                    proc = LiveCameraSessionProcessor(
                                        pipeline=pipeline,
                                        session_name="live_device_camera",
                                        source_label="device_camera",
                                        width=dw,
                                        height=dh,
                                        fps=15.0,
                                        scene_config=scene_cfg,
                                        max_frames=int(st.session_state["live_max_frames"]),
                                    )
                                    st.session_state["live_processor"] = proc
                                    st.session_state["active_session_id"] = proc.session_id

                                ann_bgr, stats = proc.process_frame(decoded)
                                st.session_state["live_last_annotated_bgr"] = ann_bgr
                                st.session_state["live_last_stats"] = stats
                                st.session_state["live_annotated_b64"] = encode_bgr_jpeg_base64(
                                    ann_bgr, max_width=720, quality=76
                                )
                                cap_target = int(st.session_state["live_max_frames"])
                                if cap_target > 0 and int(stats["frame_index"]) >= cap_target:
                                    _finalize_live_processor(status="completed")
                                    st.rerun()

                if stream_mode == "monitoring":
                    last_stats = st.session_state.get("live_last_stats")
                    if isinstance(last_stats, dict):
                        processing_status_slot.markdown(
                            f"""
                            <div class="proc-status-bar">
                              <b>🔴 LIVE</b> &nbsp;•&nbsp;
                              #{last_stats['session_id']} &nbsp;•&nbsp;
                              🎞️ {last_stats['frame_index']} &nbsp;•&nbsp;
                              ⚡ {last_stats.get('processing_fps', 0.0):.1f} FPS &nbsp;•&nbsp;
                              🚗 {last_stats['unique_vehicles']} &nbsp;•&nbsp;
                              ✓ {last_stats['selected_count']} &nbsp;•&nbsp;
                              🏠 {last_stats['inside']} &nbsp;•&nbsp;
                              🅿️ {last_stats['parked']}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        processing_status_slot.markdown(
                            """
                            <div class="proc-status-bar">
                              <b>🔴 LIVE</b> &nbsp;•&nbsp; Initializing stream &amp; detector…
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                elif preview_frame is not None and preview_meta is not None:
                    preview_caption_slot.caption(
                        f"📷 `device_camera`  •  📐 `{preview_meta.width}x{preview_meta.height}`  •  "
                        f"`{_describe_crossing_arrow(scene_cfg.counting_direction)}`"
                    )
                    _render_interactive_preview(
                        preview_frame=preview_frame,
                        preview_meta=preview_meta,
                        scene_cfg=scene_cfg,
                        canvas_key="live_scene_canvas",
                    )

                if stream_mode != "monitoring":
                    tog_col1, _ = st.columns([1.4, 3.0])
                    if device_cam_on:
                        if tog_col1.button(
                            "Turn Off Camera",
                            icon=":material/videocam_off:",
                            width="stretch",
                            help="Stop webcam/phone camera hardware tracks immediately while keeping your setup frame.",
                        ):
                            st.session_state["live_device_camera_enabled"] = False
                            st.session_state["live_connected"] = False
                            st.session_state["live_status_msg"] = "Camera turned off"
                            st.rerun()
                    else:
                        if tog_col1.button(
                            "Turn On Camera Preview",
                            icon=":material/videocam:",
                            width="stretch",
                            help="Activate your phone, tablet, or laptop camera to view live feed and capture a setup frame.",
                        ):
                            st.session_state["live_device_camera_enabled"] = True
                            st.rerun()

                live_camera_stream(
                    mode=stream_mode,
                    enabled=bool(device_cam_on or stream_mode == "monitoring"),
                    facing_mode="environment",
                    ack_seq=int(st.session_state.get("live_ack_seq", 0)),
                    annotated_b64=str(st.session_state.get("live_annotated_b64", "")),
                    stats=st.session_state.get("live_last_stats"),
                    capture_nonce=int(st.session_state.get("live_capture_nonce", 0)),
                    max_width=640,
                    jpeg_quality=0.72,
                    compact=(stream_mode != "monitoring" and preview_frame is not None),
                    key="live_device_camera_comp",
                )

            elif live_run_requested and not use_device_stream:
                st.session_state["live_run_requested"] = False
                commit_line_state(st.session_state)
                scene_cfg = _build_scene_config()
                settings.detector_confidence = float(st.session_state["scene_conf"])

                live_src = None
                last_live_bgr = {"img": None}
                live_completed = False
                try:
                    if cam_choice == "Local Camera":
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
                        last_live_bgr["img"] = ann_bgr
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
                                  <b>🔴 LIVE</b> &nbsp;•&nbsp;
                                  #{stats['session_id']} &nbsp;•&nbsp;
                                  🎞️ {stats['frame_index']} &nbsp;•&nbsp;
                                  ⚡ {stats.get('processing_fps', 0.0):.1f} FPS &nbsp;•&nbsp;
                                  🚗 {stats['unique_vehicles']} &nbsp;•&nbsp;
                                  ✓ {stats['selected_count']} &nbsp;•&nbsp;
                                  🏠 {stats['inside']} &nbsp;•&nbsp;
                                  🅿️ {stats['parked']}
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
                    final_jpg = (
                        _encode_preview_jpeg(last_live_bgr["img"], max_width=960, quality=85)
                        if last_live_bgr["img"] is not None
                        else None
                    )
                    durable_path = result.annotated_video_path
                    if durable_path and Path(durable_path).exists() and result.analytics.get("processed_frames", 0) > 1:
                        _resolve_replay_video_source(durable_path)

                    st.session_state["active_session_id"] = result.session_id
                    st.session_state["last_snapshots"] = result.snapshot_paths
                    st.session_state["completed_live_run"] = {
                        "session_id": result.session_id,
                        "annotated_video_path": durable_path,
                        "final_frame_jpeg": final_jpg,
                        "analytics": result.analytics,
                        "processing_fps": result.processing_fps,
                        "status": result.status.upper(),
                        "direction_label": _describe_crossing_arrow(scene_cfg.counting_direction),
                    }
                    live_completed = True
                except Exception as exc:
                    safe_msg = sanitize_stream_url(str(exc))
                    st.error(f"Live camera error: {safe_msg}")
                finally:
                    if live_src is not None:
                        live_src.release()
                    st.session_state["live_monitoring_active"] = False
                    st.session_state["live_stop_requested"] = False
                if live_completed:
                    st.rerun()

            elif completed_live is not None:
                a = completed_live["analytics"]
                preview_caption_slot.caption(
                    f"✅ Live Session `#{completed_live['session_id']}`  •  "
                    f"📡 `{a.get('video_path', '')}`  •  `{completed_live['direction_label']}`"
                )
                if completed_live.get("final_frame_jpeg") is not None:
                    preview_media_slot.image(
                        completed_live["final_frame_jpeg"],
                        caption=f"Final Live Frame · Session #{completed_live['session_id']}",
                        width="stretch",
                    )
                processing_status_slot.markdown(
                    f"""
                    <div class="proc-status-bar">
                      <b>✅ {completed_live['status']}</b> &nbsp;•&nbsp;
                      #{completed_live['session_id']} &nbsp;•&nbsp;
                      🎞️ {a.get('processed_frames', 0)}f &nbsp;•&nbsp;
                      ⚡ {completed_live['processing_fps']:.1f} FPS &nbsp;•&nbsp;
                      🚗 {a.get('total_vehicles_detected', 0)} &nbsp;•&nbsp;
                      ✓ {a.get('total_vehicles_passed', 0)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                vid_out = completed_live.get("annotated_video_path")
                if vid_out and Path(vid_out).exists() and a.get("processed_frames", 0) > 1:
                    st.markdown("**🎬 Live Session Replay**")
                    st.video(_resolve_replay_video_source(vid_out), format="video/mp4")
                if st.button(
                    "Back to Camera Setup",
                    icon=":material/videocam:",
                    help="Return to the live camera preview to adjust your counting line or parking bays.",
                ):
                    _release_active_replay()
                    st.session_state["completed_live_run"] = None
                    st.rerun()

            elif preview_frame is not None and preview_meta is not None:
                preview_caption_slot.caption(
                    f"📡 `{preview_meta.source_path}`  •  📐 `{preview_meta.width}x{preview_meta.height}`  •  "
                    f"🎞️ `{preview_meta.fps:.2f} fps`  •  `{_describe_crossing_arrow(scene_cfg.counting_direction)}`"
                )
                _render_interactive_preview(
                    preview_frame=preview_frame,
                    preview_meta=preview_meta,
                    scene_cfg=scene_cfg,
                    canvas_key="live_scene_canvas",
                )
            else:
                preview_media_slot.info(
                    "📹 Paste an **RTSP / HTTP** stream URL in the sidebar and click **Test Connection** (or switch to **This Device Camera**)."
                )

            btn_start, btn_stop = st.columns(2)
            btn_start.button(
                "Start Live Monitoring",
                icon=":material/sensors:",
                type="primary",
                on_click=_queue_live_run,
                disabled=bool(st.session_state["live_monitoring_active"]),
                width="stretch",
                help="Start real-time vehicle detection, tracking, and directional counting on this live camera feed.",
            )
            if btn_stop.button(
                "Stop Live Monitoring",
                icon=":material/stop:",
                on_click=_request_live_stop,
                disabled=not bool(st.session_state["live_monitoring_active"]),
                width="stretch",
                help="Stop live analysis and save a replayable recording and traffic summary.",
            ):
                st.warning("⏸️ Stop signal queued.")

# ===========================================================================
# TAB 2 — TRAFFIC SUMMARY
# ===========================================================================
with tab_analytics:
    if active_sid is None:
        st.info("📊 Select a saved run in the sidebar or analyze a video first.")
    else:
        m = analytics_svc.get_session_analytics(active_sid)
        if not m.get("available"):
            st.warning(m.get("reason", "Session unavailable"))
        else:
            a_top, a_cfg = st.columns([5.2, 1.0], gap="small")
            a_top.caption(
                f"🗂️ `#{m['session_id']}` `{m['session_name']}`  •  "
                f"{'🎬' if m['source_type'] == 'video' else '📡'} `{m['source_type']}`  •  "
                f"🧭 `{m['selected_direction_label']}`  •  `{m['status']}`"
            )
            with a_cfg.popover(
                "Run Config",
                icon=":material/settings:",
                width="stretch",
                help="Inspect the exact counting line, direction, and thresholds saved with this run.",
            ):
                st.json(m.get("session_config", {}))

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("🚗 Vehicles Seen", m["total_vehicles_detected"], help="Total distinct vehicles tracked anywhere in the frame")
            c2.metric("✓ Counted (Arrow)", m["total_vehicles_passed"], help=f"Vehicles that crossed along {m['selected_direction_label']}")
            c3.metric("⇄ Opposite Flow", m["opposite_direction_count"], help="Tracked crossings moving in the opposite direction")
            c4.metric("⤵️ Entered / Exited", f"{m['total_entries']} / {m['total_exits']}", help="Vehicles entering vs. leaving the monitored road area")
            c5.metric("🏠 Currently Inside", m["vehicles_currently_inside"], help="Vehicles still inside the monitored area at the end of the run")
            c6.metric("🅿️ Parked Alerts", m["currently_parked_count"], help="Vehicles that remained still inside a parking bay past the wait limit")

            snaps = st.session_state.get("last_snapshots") or []
            view_opts = ["📊 Category Charts", "📸 Snapshots"] if snaps else ["📊 Category Charts"]
            ana_view = st.segmented_control(
                "Analytics View",
                options=view_opts,
                default=view_opts[0],
                label_visibility="collapsed",
                help="Switch between vehicle category charts and saved event snapshots.",
            )
            if ana_view == "📸 Snapshots" and snaps:
                cols = st.columns(min(3, len(snaps)))
                for col, sp in zip(cols, snaps):
                    if Path(sp).exists():
                        col.image(sp, caption=Path(sp).name, width="stretch")
            else:
                col_l, col_r = st.columns(2)
                with col_l:
                    st.caption(f"✓ Counted Along Arrow ({m['selected_direction_label']})")
                    st.bar_chart(
                        pd.Series(m["passed_by_category"])
                        if m["passed_by_category"]
                        else pd.Series({"none": 0})
                    )
                with col_r:
                    st.caption("🚗 All Tracked Vehicles by Type")
                    st.bar_chart(
                        pd.Series(m["detected_by_category"])
                        if m["detected_by_category"]
                        else pd.Series({"none": 0})
                    )

            if m.get("van_note"):
                st.caption(f"ℹ️ {m['van_note']}")

# ===========================================================================
# TAB 3 — VEHICLE LOGS
# ===========================================================================
with tab_events:
    if active_sid is None:
        st.info("📋 No saved run selected.")
    else:
        ev_bar1, ev_bar2 = st.columns([3.5, 1.3], gap="small")
        ev_view = ev_bar1.segmented_control(
            "Log Table View",
            options=["🚗 Vehicles", "🔢 Counting", "🅿️ Parking", "🚪 Entry / Exit"],
            default="🚗 Vehicles",
            label_visibility="collapsed",
            help="Choose which event log table to display.",
        )
        cat_filter = ev_bar2.selectbox(
            "Filter Category",
            options=["All", "car", "truck", "bus", "motorcycle"],
            format_func=lambda c: "🏷️ All Types" if c == "All" else f"🏷️ {c}",
            label_visibility="collapsed",
            help="Filter table rows by vehicle type.",
        )

        if ev_view == "🔢 Counting":
            rows = [
                {
                    "Track": e.track_id,
                    "Category": e.category,
                    "Direction": e.direction,
                    "Frame": e.frame_index,
                }
                for e in repo.get_counting_events(active_sid)
                if cat_filter == "All" or e.category == cat_filter
            ]
        elif ev_view == "🅿️ Parking":
            rows = [
                {
                    "Track": e.track_id,
                    "Status": e.status,
                    "Dwell (s)": round(e.stationary_duration_sec, 1),
                    "Frame": e.frame_index,
                }
                for e in repo.get_parking_events(active_sid)
            ]
        elif ev_view == "🚪 Entry / Exit":
            rows = [
                {
                    "Track": e.track_id,
                    "Event": e.event_type,
                    "Direction": e.movement_direction,
                    "Frame": e.frame_index,
                }
                for e in repo.get_entry_exit_events(active_sid)
            ]
        else:
            rows = [
                {
                    "Track": v.track_id,
                    "Category": v.primary_category,
                    "First Frame": v.first_seen_frame,
                    "Last Frame": v.last_seen_frame,
                    "Confidence": round(v.max_confidence, 3),
                }
                for v in repo.get_session_vehicles(active_sid)
                if cat_filter == "All" or v.primary_category == cat_filter
            ]

        st.caption(f"📋 `{len(rows)}` record(s)")
        st.dataframe(rows, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Developer Credit Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="cmd-footer">
  Developed by Sameer Adnan<br/>
  Contact: +91 8197359747
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Nature-Themed Conversational LangGraph Chatbot (Auto-Popup + Streaming)
# ---------------------------------------------------------------------------
_CHAT_SUGGESTED_QUESTIONS = [
    "How many cars have passed?",
    "Are any cars parked?",
    "Vehicles entered and exited?",
    "Summary of vehicle activity?",
]
_CHAT_OTHER_OPTION = "Other - I will type my own question below"


def _stream_answer_chunks(text: str):
    """Yield word tokens smoothly for Streamlit st.write_stream effect."""
    words = text.split(" ")
    delay = 0.015 if len(words) <= 60 else 0.008
    for idx, word in enumerate(words):
        yield word if idx == 0 else f" {word}"
        time.sleep(delay)


def _render_chatbot_body(scope: str) -> None:
    """Render Bioluminescent Holo-Orb LangGraph UI (compact floating dock or dual-pane fullscreen)."""
    threads: list[str] = list(st.session_state.get("chat_threads") or ["chat_1"])
    cur_thread = str(st.session_state.get("chat_active_thread") or threads[0])
    if cur_thread not in threads:
        cur_thread = threads[0]
        st.session_state["chat_active_thread"] = cur_thread

    avail_sessions = analytics_svc.list_sessions_summary()
    chat_sid = st.session_state.get("active_session_id")
    use_llm = bool(st.session_state.get("chat_use_llm", True))

    def _on_new_chat() -> None:
        t_list = list(st.session_state.get("chat_threads") or ["chat_1"])
        next_seq = int(st.session_state.get("chat_thread_seq", 1)) + 1
        new_tid = f"chat_{next_seq}"
        st.session_state["chat_thread_seq"] = next_seq
        st.session_state["chat_threads"] = t_list + [new_tid]
        st.session_state["chat_active_thread"] = new_tid
        st.session_state["chat_last_response"] = None
        st.session_state["chat_stream_pending"] = False

    def _on_clear_chat() -> None:
        t_list = list(st.session_state.get("chat_threads") or ["chat_1"])
        active_t = str(st.session_state.get("chat_active_thread") or t_list[0])
        next_seq = int(st.session_state.get("chat_thread_seq", 1)) + 1
        fresh_tid = f"chat_{next_seq}"
        st.session_state["chat_thread_seq"] = next_seq
        st.session_state["chat_threads"] = [fresh_tid if t == active_t else t for t in t_list]
        st.session_state["chat_active_thread"] = fresh_tid
        st.session_state["chat_last_response"] = None
        st.session_state["chat_stream_pending"] = False

    if scope == "pop":
        st.markdown(
            f'<div class="vic-holo-orb">✦</div>'
            f'<div class="vic-holo-header">'
            f'<div><div class="vic-holo-title">Traffic AI</div>'
            f'<div class="vic-holo-sub">Session #{chat_sid if chat_sid is not None else "—"} · 7 LangGraph Tools</div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        c_sel, c_new, c_clr, c_fs, c_min = st.columns([2.0, 0.62, 0.62, 0.62, 0.62], gap="small", vertical_alignment="center")
        sel_thread = c_sel.selectbox(
            "Chat Thread",
            options=threads,
            index=threads.index(cur_thread),
            format_func=lambda t: t.replace("chat_", "Chat "),
            key=f"{scope}_thread_sel",
            label_visibility="collapsed",
            help="Switch between saved conversation threads.",
        )
        if sel_thread != cur_thread:
            st.session_state["chat_active_thread"] = sel_thread
            cur_thread = sel_thread

        c_new.button("", icon=":material/add:", key=f"{scope}_new_chat", on_click=_on_new_chat, width="stretch", help="New conversation")
        c_clr.button("", icon=":material/delete_sweep:", key=f"{scope}_clear_chat", on_click=_on_clear_chat, width="stretch", help="Clear conversation")
        if c_fs.button("", icon=":material/open_in_full:", key=f"{scope}_fs_open", width="stretch", help="Expand to full-screen Holo-Orb studio"):
            st.session_state["chat_fullscreen"] = True
            st.rerun()
        if c_min.button("", icon=":material/remove:", key=f"{scope}_min_btn", width="stretch", help="Minimize chatbot"):
            st.session_state["chat_open"] = False
            st.rerun()

        st.markdown('<div class="vic-holo-ribbon"></div>', unsafe_allow_html=True)

        session_label = f"Session #{chat_sid}" if chat_sid is not None else "No DB Session"
        with st.expander(f"Context · {session_label}", expanded=False):
            if avail_sessions:
                sid_opts = [int(s["session_id"]) for s in avail_sessions]
                sid_labels = {
                    int(s["session_id"]): f"#{s['session_id']} · {s['session_name']} ({s['processed_frames']}f)"
                    for s in avail_sessions
                }
                cur_idx = sid_opts.index(chat_sid) if chat_sid in sid_opts else 0
                picked_sid = st.selectbox(
                    "Chat Session Context",
                    options=sid_opts,
                    index=cur_idx,
                    format_func=lambda sid: sid_labels[sid],
                    key=f"{scope}_sid_sel",
                    help="Choose which processed run to query (or type 'switch to session 1').",
                )
                if picked_sid != chat_sid:
                    st.session_state["active_session_id"] = picked_sid
                    chat_sid = picked_sid
            else:
                st.caption("No processed DB sessions yet.")
            use_llm = st.checkbox(
                "Friendly Ollama AI Phrasing",
                value=use_llm,
                key=f"{scope}_use_llm_chk",
                help="Friendly, short answers grounded strictly against SQLite.",
            )
            st.session_state["chat_use_llm"] = bool(use_llm)

        main_host = st.container()
    else:
        # Full-Screen Dual-Pane Bioluminescent Holo-Orb Studio
        rail_col, main_host = st.columns([1.05, 3.1], gap="medium")
        with rail_col:
            st.markdown(
                '<div class="vic-holo-rail-badge">'
                '<div class="vic-holo-title">✦ Traffic AI Studio</div>'
                '<div class="vic-holo-sub">Bioluminescent Holo-Orb · LangGraph</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            sel_thread = st.selectbox(
                "Conversation Thread",
                options=threads,
                index=threads.index(cur_thread),
                format_func=lambda t: t.replace("chat_", "Chat "),
                key=f"{scope}_thread_sel",
                help="Switch between saved conversation threads.",
            )
            if sel_thread != cur_thread:
                st.session_state["chat_active_thread"] = sel_thread
                cur_thread = sel_thread

            rb1, rb2 = st.columns(2, gap="small")
            rb1.button("New", icon=":material/add:", key=f"{scope}_new_chat", on_click=_on_new_chat, width="stretch", help="New conversation")
            rb2.button("Clear", icon=":material/delete_sweep:", key=f"{scope}_clear_chat", on_click=_on_clear_chat, width="stretch", help="Clear messages")

            if avail_sessions:
                sid_opts = [int(s["session_id"]) for s in avail_sessions]
                sid_labels = {
                    int(s["session_id"]): f"#{s['session_id']} · {s['session_name']} ({s['processed_frames']}f)"
                    for s in avail_sessions
                }
                cur_idx = sid_opts.index(chat_sid) if chat_sid in sid_opts else 0
                picked_sid = st.selectbox(
                    "Active Database Session",
                    options=sid_opts,
                    index=cur_idx,
                    format_func=lambda sid: sid_labels[sid],
                    key=f"{scope}_sid_sel",
                    help="Switch which processed run the chatbot queries.",
                )
                if picked_sid != chat_sid:
                    st.session_state["active_session_id"] = picked_sid
                    chat_sid = picked_sid

            use_llm = st.checkbox(
                "Friendly Ollama AI Phrasing",
                value=use_llm,
                key=f"{scope}_use_llm_chk",
                help="Friendly, short answers grounded strictly against SQLite.",
            )
            st.session_state["chat_use_llm"] = bool(use_llm)

        with main_host:
            fh1, fh2 = st.columns([4.2, 0.85], gap="small", vertical_alignment="center")
            fh1.markdown(
                f'<div class="vic-holo-title">Conversational Traffic Analytics</div>'
                f'<div class="vic-holo-sub">Session #{chat_sid if chat_sid is not None else "—"} · Verified 7-Tool SQLite Graph</div>',
                unsafe_allow_html=True,
            )
            if fh2.button("Compact", icon=":material/close_fullscreen:", key=f"{scope}_fs_close", width="stretch", help="Return to compact chat"):
                st.session_state["chat_fullscreen"] = False
                st.rerun()
            st.markdown('<div class="vic-holo-ribbon"></div>', unsafe_allow_html=True)

    with main_host:
        hist_height = 410 if scope == "fs" else 240
        history_box = st.container(height=hist_height, border=False)

        cur_thread = str(st.session_state.get("chat_active_thread") or cur_thread)
        client_uid = str(st.session_state.get("chat_client_uid") or "default")
        lg_tid = f"{client_uid}:{cur_thread}"
        thread_hist_pre = chatbot.get_history(thread_id=lg_tid)
        session_hist_pre = list((st.session_state.get("chat_histories") or {}).get(cur_thread) or [])
        existing_hist = thread_hist_pre if thread_hist_pre else session_hist_pre

        selected_option_prompt: Optional[str] = None
        custom_prompt_requested = False

        typed_q = st.chat_input(
            "Type your question here...",
            key=f"{scope}_chat_input",
        )

        with history_box:
            if not existing_hist and not typed_q:
                with st.chat_message("assistant"):
                    st.markdown(
                        f"Hello! Nice to meet you"
                        f"{f' (Session #{chat_sid})' if chat_sid is not None else ''}. "
                        "Choose a topic below, or pick 'Other':"
                    )
                    for idx, q_opt in enumerate(_CHAT_SUGGESTED_QUESTIONS):
                        if st.button(q_opt, key=f"{scope}_opt_{idx}", width="stretch"):
                            selected_option_prompt = q_opt
                    if st.button(_CHAT_OTHER_OPTION, key=f"{scope}_opt_other", width="stretch"):
                        custom_prompt_requested = True

        active_prompt = selected_option_prompt or typed_q
        if custom_prompt_requested and not active_prompt:
            histories = dict(st.session_state.get("chat_histories") or {})
            histories[cur_thread] = [
                {
                    "role": "assistant",
                    "content": "Sure thing! Go ahead and type your question in the box below whenever you're ready.",
                }
            ]
            st.session_state["chat_histories"] = histories
            st.session_state["chat_stream_pending"] = True
            st.rerun()

        if active_prompt:
            resp = chatbot.ask(
                active_prompt,
                session_id=chat_sid,
                use_llm=use_llm,
                thread_id=lg_tid,
            )
            if resp.active_session_id is not None and resp.active_session_id != chat_sid:
                st.session_state["active_session_id"] = resp.active_session_id
            histories = dict(st.session_state.get("chat_histories") or {})
            histories[cur_thread] = chatbot.get_history(thread_id=lg_tid)
            st.session_state["chat_histories"] = histories
            st.session_state["chat_stream_pending"] = True
            st.session_state["chat_last_response"] = {
                "answer": resp.answer,
                "intent": resp.intent,
                "tools_called": resp.tools_called,
                "classifier_source": resp.classifier_source,
                "llm_provider_used": resp.llm_provider_used,
                "grounded": resp.grounded,
                "validation_note": resp.validation_note,
                "thread_id": cur_thread,
                "active_session_id": resp.active_session_id,
                "query_results": resp.query_results,
            }

        thread_hist = chatbot.get_history(thread_id=lg_tid)
        session_hist = list((st.session_state.get("chat_histories") or {}).get(cur_thread) or [])
        display_hist = thread_hist if thread_hist else session_hist
        stream_now = bool(st.session_state.get("chat_stream_pending", False))

        if display_hist:
            with history_box:
                last_idx = len(display_hist) - 1
                for idx, msg in enumerate(display_hist):
                    with st.chat_message(msg["role"]):
                        if msg["role"] == "assistant" and stream_now and idx == last_idx:
                            st.write_stream(_stream_answer_chunks(str(msg["content"])))
                        else:
                            st.markdown(msg["content"])
            if stream_now:
                st.session_state["chat_stream_pending"] = False

        last_resp = st.session_state.get("chat_last_response")
        if isinstance(last_resp, dict) and last_resp.get("answer"):
            with st.expander("How It Answered", expanded=False):
                st.write(
                    {
                        "intent": last_resp["intent"],
                        "tools_called": last_resp.get("tools_called", []),
                        "classifier_source": last_resp["classifier_source"],
                        "llm_provider_used": last_resp["llm_provider_used"],
                        "grounded": last_resp["grounded"],
                        "validation_note": last_resp["validation_note"],
                        "thread_id": last_resp.get("thread_id"),
                        "active_session_id": last_resp.get("active_session_id"),
                    }
                )
                st.json(last_resp["query_results"])


if bool(st.session_state.get("chat_fullscreen", False)):
    with st.container(key="vic_chat_fullscreen"):
        _render_chatbot_body(scope="fs")
else:
    if bool(st.session_state.get("chat_open", False)):
        with st.container(key="vic_chat_dock"):
            _render_chatbot_body(scope="pop")
    with st.container(key="vic_chat_fab"):
        is_chat_open = bool(st.session_state.get("chat_open", False))
        if st.button(
            "",
            icon=":material/auto_awesome:",
            key="vic_chat_open_btn",
            type="secondary",
            help="Close Traffic AI Assistant" if is_chat_open else "Open Traffic AI Assistant",
        ):
            st.session_state["chat_open"] = not is_chat_open
            st.rerun()
