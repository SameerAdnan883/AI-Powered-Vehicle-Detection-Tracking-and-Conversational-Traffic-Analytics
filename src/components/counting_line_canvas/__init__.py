"""Interactive HTML5 canvas Streamlit component for drawing and dragging the counting line."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import streamlit.components.v1 as components

from src.components.counting_line_canvas.geometry import (
    canvas_to_normalized,
    clamp01,
    compute_aspect_preserving_size,
    line_canvas_to_normalized,
    move_line_normalized,
    normalized_to_frame_pixels,
)
from src.components.counting_line_canvas.state import (
    DEFAULT_COUNTING_LINE,
    DIAGONAL_PRESET_LINE,
    ZONE_PALETTE_BGR,
    ZONE_PALETTE_HEX,
    add_parking_zone,
    apply_canvas_event,
    clear_parking_zones,
    commit_line_state,
    delete_parking_zone,
    init_line_state,
    init_parking_zones_state,
    normalize_rect_bounds,
    rename_parking_zone,
    reset_line_state,
    set_current_line,
    sync_video_source_line,
    update_parking_zone_rect,
    zones_to_config_polygons,
)

_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
_COMPONENT_FUNC = components.declare_component(
    "counting_line_canvas",
    path=str(_FRONTEND_DIR),
)


def encode_frame_to_jpeg_base64(frame_bgr: np.ndarray, quality: int = 88) -> str:
    """Encode an OpenCV BGR image as a base64 JPEG data string."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode preview frame to JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def counting_line_canvas(
    frame_bgr: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    direction: str = "a_to_b",
    tool_mode: str = "draw",
    epoch: int = 0,
    ack_event_id: Optional[str] = None,
    parking_zones: Optional[List[Dict[str, Any]]] = None,
    selected_zone_id: Optional[str] = None,
    zone_next_num: int = 1,
    key: str = "counting_line_canvas",
) -> Optional[Dict[str, Any]]:
    """Render interactive counting-line & multi-zone parking canvas and return edits."""
    h, w = frame_bgr.shape[:2]
    img_b64 = encode_frame_to_jpeg_base64(frame_bgr)
    return _COMPONENT_FUNC(
        image_b64=img_b64,
        image_width=int(w),
        image_height=int(h),
        ax=float(clamp01(ax)),
        ay=float(clamp01(ay)),
        bx=float(clamp01(bx)),
        by=float(clamp01(by)),
        direction=str(direction),
        tool_mode=str(tool_mode),
        epoch=int(epoch),
        ack_event_id=ack_event_id,
        parking_zones=list(parking_zones or []),
        selected_zone_id=selected_zone_id,
        zone_next_num=int(zone_next_num),
        key=key,
        default=None,
    )


__all__ = [
    "counting_line_canvas",
    "encode_frame_to_jpeg_base64",
    "clamp01",
    "canvas_to_normalized",
    "line_canvas_to_normalized",
    "move_line_normalized",
    "normalized_to_frame_pixels",
    "compute_aspect_preserving_size",
    "DEFAULT_COUNTING_LINE",
    "DIAGONAL_PRESET_LINE",
    "ZONE_PALETTE_HEX",
    "ZONE_PALETTE_BGR",
    "apply_canvas_event",
    "commit_line_state",
    "init_line_state",
    "init_parking_zones_state",
    "normalize_rect_bounds",
    "add_parking_zone",
    "update_parking_zone_rect",
    "rename_parking_zone",
    "delete_parking_zone",
    "clear_parking_zones",
    "zones_to_config_polygons",
    "reset_line_state",
    "set_current_line",
    "sync_video_source_line",
]
