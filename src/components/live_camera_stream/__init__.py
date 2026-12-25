"""Interactive HTML5 live device camera component for phones, tablets, and laptops."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import streamlit.components.v1 as components

_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
_COMPONENT_FUNC = components.declare_component(
    "live_camera_stream",
    path=str(_FRONTEND_DIR),
)


def decode_base64_jpeg_bgr(data_b64: str) -> Optional[np.ndarray]:
    """Decode base64 JPEG (raw or data URL) into an OpenCV BGR ndarray."""
    if not data_b64 or not isinstance(data_b64, str):
        return None
    raw_part = data_b64.split(",", 1)[-1]
    try:
        raw_bytes = base64.b64decode(raw_part)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
    except Exception:
        return None
    return None


def encode_bgr_jpeg_base64(
    frame_bgr: np.ndarray,
    max_width: int = 720,
    quality: int = 76,
) -> str:
    """Encode an OpenCV BGR frame into compact base64 JPEG for component transport."""
    h, w = frame_bgr.shape[:2]
    target = frame_bgr
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        target = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", target, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode live annotated frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def live_camera_stream(
    mode: str = "preview",
    enabled: bool = False,
    facing_mode: str = "environment",
    ack_seq: int = 0,
    annotated_b64: Optional[str] = None,
    stats: Optional[Dict[str, Any]] = None,
    capture_nonce: int = 0,
    max_width: int = 640,
    jpeg_quality: float = 0.72,
    compact: bool = False,
    key: str = "live_camera_stream",
) -> Optional[Dict[str, Any]]:
    """Render continuous getUserMedia camera streamer synced with backend inference ack_seq."""
    return _COMPONENT_FUNC(
        mode=str(mode),
        enabled=bool(enabled),
        facing_mode=str(facing_mode),
        ack_seq=int(ack_seq),
        annotated_b64=annotated_b64 or "",
        stats=dict(stats or {}),
        capture_nonce=int(capture_nonce),
        max_width=int(max_width),
        jpeg_quality=float(jpeg_quality),
        compact=bool(compact),
        key=key,
        default=None,
    )


__all__ = [
    "live_camera_stream",
    "decode_base64_jpeg_bgr",
    "encode_bgr_jpeg_base64",
]
