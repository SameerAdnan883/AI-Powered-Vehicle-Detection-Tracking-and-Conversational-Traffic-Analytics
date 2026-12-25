"""Pure coordinate conversion and rigid line-manipulation helpers for the canvas editor."""

from __future__ import annotations

from typing import Tuple


def clamp01(val: float) -> float:
    """Clamp a normalized coordinate to [0.0, 1.0]."""
    return max(0.0, min(1.0, float(val)))


def canvas_to_normalized(
    x_canvas: float,
    y_canvas: float,
    canvas_width: float,
    canvas_height: float,
) -> Tuple[float, float]:
    """Convert canvas pixel coordinates into [0.0, 1.0] normalized coordinates."""
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Canvas width and height must be positive")
    return (
        round(clamp01(x_canvas / float(canvas_width)), 4),
        round(clamp01(y_canvas / float(canvas_height)), 4),
    )


def line_canvas_to_normalized(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    canvas_width: float,
    canvas_height: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Convert two canvas endpoints into normalized ((ax, ay), (bx, by)) points."""
    a = canvas_to_normalized(x1, y1, canvas_width, canvas_height)
    b = canvas_to_normalized(x2, y2, canvas_width, canvas_height)
    return a, b


def move_line_normalized(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    dx_norm: float,
    dy_norm: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Translate an entire line segment rigidly while staying within [0.0, 1.0] bounds."""
    min_x, max_x = min(ax, bx), max(ax, bx)
    min_y, max_y = min(ay, by), max(ay, by)

    # Bound delta so the line preserves its exact length and angle without squashing at edges
    clamped_dx = max(-min_x, min(1.0 - max_x, float(dx_norm)))
    clamped_dy = max(-min_y, min(1.0 - max_y, float(dy_norm)))

    return (
        (round(clamp01(ax + clamped_dx), 4), round(clamp01(ay + clamped_dy), 4)),
        (round(clamp01(bx + clamped_dx), 4), round(clamp01(by + clamped_dy), 4)),
    )


def normalized_to_frame_pixels(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    frame_width: int,
    frame_height: int,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Map normalized [0.0, 1.0] endpoints to integer video frame pixel coordinates."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    return (
        (int(round(clamp01(ax) * frame_width)), int(round(clamp01(ay) * frame_height))),
        (int(round(clamp01(bx) * frame_width)), int(round(clamp01(by) * frame_height))),
    )


def compute_aspect_preserving_size(
    frame_width: int,
    frame_height: int,
    max_width: int = 860,
) -> Tuple[int, int]:
    """Compute display dimensions preserving original video aspect ratio."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    if frame_width <= max_width:
        return frame_width, frame_height
    scale = float(max_width) / float(frame_width)
    return max_width, max(1, int(round(frame_height * scale)))
