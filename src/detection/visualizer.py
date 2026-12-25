"""OpenCV visualization helpers for detections, scene previews, directional arrows, and tracking."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.schemas import Detection, ParkingStatusUpdate, TrackedObject

CATEGORY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (60, 220, 100),
    "bus": (255, 175, 40),
    "truck": (60, 140, 255),
    "van": (220, 120, 240),
    "motorcycle": (255, 220, 40),
    "bicycle": (180, 240, 80),
    "others": (180, 180, 180),
}

PARKING_STATUS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "moving": (60, 220, 100),
    "temporarily_stopped": (0, 210, 255),
    "potentially_parked": (40, 60, 255),
    "exited_region": (170, 170, 170),
}

ZONE_COLORS_BGR: Tuple[Tuple[int, int, int], ...] = (
    (11, 158, 245),   # Amber Gold
    (153, 72, 236),   # Magenta Pink
    (247, 85, 168),   # Violet Purple
    (22, 115, 249),   # Tangerine Orange
    (248, 189, 56),   # Sky Blue
    (8, 179, 234),    # Warm Yellow
    (133, 113, 251),  # Coral Rose
    (191, 212, 45),   # Teal
)


def draw_detections(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Render raw detection boxes, categories, and confidence scores onto a frame copy."""
    canvas = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox.as_xyxy()]
        color = CATEGORY_COLORS.get(det.category, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{det.category} {det.confidence:.2f}"
        _draw_label_box(canvas, label, (x1, max(18, y1 - 4)), color)
    return canvas


def _draw_rois(
    canvas: np.ndarray,
    parking_zones: Optional[Sequence[Tuple[str, List[Tuple[int, int]]]]] = None,
    monitored_zone: Optional[List[Tuple[int, int]]] = None,
    parking_label_suffix: str = "",
) -> None:
    if monitored_zone and len(monitored_zone) >= 3:
        pts = np.array(monitored_zone, dtype=np.int32)
        # Distinct muted violet-slate boundary so it never visually competes with the cyan counting line
        cv2.polylines(canvas, [pts], isClosed=True, color=(205, 130, 155), thickness=1, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            "MONITORED ZONE",
            (monitored_zone[0][0] + 6, max(18, monitored_zone[0][1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (205, 150, 175),
            1,
            cv2.LINE_AA,
        )

    if parking_zones:
        scale_f = max(1.0, min(3.0, min(canvas.shape[0], canvas.shape[1]) / 540.0))
        border_thick = max(2, int(round(2.2 * scale_f)))
        font_scale = 0.44 * scale_f
        font_thick = max(1, int(round(1.1 * scale_f)))
        for idx, (zone_name, poly) in enumerate(parking_zones):
            if len(poly) >= 3:
                color = ZONE_COLORS_BGR[idx % len(ZONE_COLORS_BGR)]
                pts = np.array(poly, dtype=np.int32)
                # Blend only the tight ROI bounding box instead of copying the full-resolution frame
                h, w = canvas.shape[:2]
                rx1 = max(0, int(pts[:, 0].min()))
                ry1 = max(0, int(pts[:, 1].min()))
                rx2 = min(w, int(pts[:, 0].max()) + 1)
                ry2 = min(h, int(pts[:, 1].max()) + 1)
                if rx2 > rx1 and ry2 > ry1:
                    sub = canvas[ry1:ry2, rx1:rx2]
                    overlay = sub.copy()
                    shifted = pts - np.array([rx1, ry1], dtype=np.int32)
                    cv2.fillPoly(overlay, [shifted], color)
                    cv2.addWeighted(overlay, 0.16, sub, 0.84, 0, sub)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=border_thick, lineType=cv2.LINE_AA)
                label = f"PARK ROI: {zone_name}{parking_label_suffix}"
                cv2.putText(
                    canvas,
                    label,
                    (poly[0][0] + int(6 * scale_f), max(int(20 * scale_f), poly[0][1] + int(18 * scale_f))),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color,
                    font_thick,
                    cv2.LINE_AA,
                )


def _draw_counting_line_with_arrows(
    canvas: np.ndarray,
    counting_line: Tuple[Tuple[int, int], Tuple[int, int]],
    selected_direction: str = "both",
) -> None:
    """Draw virtual counting line, endpoints A/B, and crossing direction arrows.

    Using 2D cross product orientation (B - A) x (P - A):
    - Vector n_plus = (-u_y, u_x) points to the positive-orientation side.
    - Crossing negative -> positive ("a_to_b" / "inbound") moves along +n_plus.
    - Crossing positive -> negative ("b_to_a" / "outbound") moves along -n_plus.
    """
    p1, p2 = counting_line
    scale_f = max(1.0, min(3.5, min(canvas.shape[0], canvas.shape[1]) / 540.0))
    line_thick = max(3, int(round(3.5 * scale_f)))
    cv2.line(canvas, p1, p2, (255, 229, 0), line_thick, cv2.LINE_AA)

    # Endpoint markers A and B with crisp dark border and centered readable letters
    marker_r = max(12, int(round(13.0 * scale_f)))
    border_r = marker_r + max(2, int(round(2.5 * scale_f)))
    marker_font = cv2.FONT_HERSHEY_SIMPLEX
    marker_fscale = 0.58 * scale_f
    marker_fthick = max(2, int(round(1.8 * scale_f)))
    for pt, tag in ((p1, "A"), (p2, "B")):
        cv2.circle(canvas, pt, border_r, (15, 20, 30), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, marker_r, (255, 229, 0), -1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(tag, marker_font, marker_fscale, marker_fthick)
        cv2.putText(
            canvas,
            tag,
            (int(round(pt[0] - tw / 2.0)), int(round(pt[1] + th / 2.0))),
            marker_font,
            marker_fscale,
            (15, 20, 30),
            marker_fthick,
            cv2.LINE_AA,
        )

    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return

    ux, uy = dx / length, dy / length
    # n_plus matches negative -> positive transition (a_to_b)
    nx, ny = -uy, ux

    arrow_len = max(46, min(260, int(round(min(canvas.shape[0], canvas.shape[1]) * 0.14))))
    outline_thick = max(6, int(round(7.5 * scale_f)))
    active_thick = max(4, int(round(4.5 * scale_f)))
    inactive_thick = max(2, int(round(1.8 * scale_f)))

    for frac in (0.35, 0.65):
        mx = p1[0] + dx * frac
        my = p1[1] + dy * frac

        # A -> B arrow (+n_plus)
        a2b_tail = (int(round(mx - nx * arrow_len * 0.60)), int(round(my - ny * arrow_len * 0.60)))
        a2b_tip = (int(round(mx + nx * arrow_len * 0.85)), int(round(my + ny * arrow_len * 0.85)))

        # B -> A arrow (-n_plus)
        b2a_tail = (int(round(mx + nx * arrow_len * 0.60)), int(round(my + ny * arrow_len * 0.60)))
        b2a_tip = (int(round(mx - nx * arrow_len * 0.85)), int(round(my - ny * arrow_len * 0.85)))

        if selected_direction == "a_to_b":
            cv2.arrowedLine(canvas, b2a_tail, b2a_tip, (110, 120, 135), inactive_thick, cv2.LINE_AA, tipLength=0.30)
            cv2.arrowedLine(canvas, a2b_tail, a2b_tip, (15, 20, 30), outline_thick, cv2.LINE_AA, tipLength=0.40)
            cv2.arrowedLine(canvas, a2b_tail, a2b_tip, (80, 255, 120), active_thick, cv2.LINE_AA, tipLength=0.38)
        elif selected_direction == "b_to_a":
            cv2.arrowedLine(canvas, a2b_tail, a2b_tip, (110, 120, 135), inactive_thick, cv2.LINE_AA, tipLength=0.30)
            cv2.arrowedLine(canvas, b2a_tail, b2a_tip, (15, 20, 30), outline_thick, cv2.LINE_AA, tipLength=0.40)
            cv2.arrowedLine(canvas, b2a_tail, b2a_tip, (80, 255, 120), active_thick, cv2.LINE_AA, tipLength=0.38)
        else:
            cv2.arrowedLine(canvas, a2b_tail, a2b_tip, (15, 20, 30), outline_thick, cv2.LINE_AA, tipLength=0.40)
            cv2.arrowedLine(canvas, a2b_tail, a2b_tip, (255, 229, 0), active_thick, cv2.LINE_AA, tipLength=0.38)
            cv2.arrowedLine(canvas, b2a_tail, b2a_tip, (15, 20, 30), outline_thick, cv2.LINE_AA, tipLength=0.40)
            cv2.arrowedLine(canvas, b2a_tail, b2a_tip, (255, 229, 0), active_thick, cv2.LINE_AA, tipLength=0.38)

    mid_x = int(round((p1[0] + p2[0]) / 2.0))
    mid_y = int(round((p1[1] + p2[1]) / 2.0))
    if selected_direction == "a_to_b":
        badge = "COUNT: A -> B (ACTIVE)"
        badge_color = (80, 255, 120)
    elif selected_direction == "b_to_a":
        badge = "COUNT: B -> A (ACTIVE)"
        badge_color = (80, 255, 120)
    else:
        badge = "COUNTING LINE (BOTH)"
        badge_color = (255, 229, 0)
    _draw_label_box(
        canvas,
        badge,
        (max(10, mid_x - int(round(95 * scale_f))), max(int(round(26 * scale_f)), mid_y - int(round(16 * scale_f)))),
        badge_color,
        font_scale=0.50 * scale_f,
        thickness=max(1, int(round(1.3 * scale_f))),
    )


def draw_scene_preview(
    frame: np.ndarray,
    detections: Sequence[Detection],
    counting_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
    selected_direction: str = "a_to_b",
    parking_zones: Optional[Sequence[Tuple[str, List[Tuple[int, int]]]]] = None,
    monitored_zone: Optional[List[Tuple[int, int]]] = None,
    parking_threshold_sec: float = 4.0,
    include_counting_line: bool = True,
) -> np.ndarray:
    """Render first-frame scene preview with detections, ROIs, and optional counting line."""
    canvas = draw_detections(frame, detections)
    _draw_rois(
        canvas,
        parking_zones=parking_zones,
        monitored_zone=monitored_zone,
        parking_label_suffix=f" (>={parking_threshold_sec:.1f}s dwell)",
    )
    if include_counting_line and counting_line is not None:
        _draw_counting_line_with_arrows(canvas, counting_line, selected_direction=selected_direction)
    return canvas


def draw_tracked_scene(
    frame: np.ndarray,
    tracks: Sequence[TrackedObject],
    counting_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
    parking_zones: Optional[Sequence[Tuple[str, List[Tuple[int, int]]]]] = None,
    monitored_zone: Optional[List[Tuple[int, int]]] = None,
    parking_statuses: Optional[Dict[int, ParkingStatusUpdate]] = None,
    hud_lines: Optional[Sequence[str]] = None,
    selected_direction: str = "both",
    in_place: bool = False,
) -> np.ndarray:
    """Render tracks, trajectories, virtual counting line + arrows, ROIs, and analytics HUD."""
    canvas = frame if in_place else frame.copy()
    _draw_rois(canvas, parking_zones=parking_zones, monitored_zone=monitored_zone)

    if counting_line is not None:
        _draw_counting_line_with_arrows(canvas, counting_line, selected_direction=selected_direction)

    # Tracked vehicles + trajectory tails
    for tr in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox.as_xyxy()]
        p_status = parking_statuses.get(tr.track_id) if parking_statuses else None
        color = CATEGORY_COLORS.get(tr.category, (200, 200, 200))
        if p_status and p_status.status in {"temporarily_stopped", "potentially_parked"}:
            color = PARKING_STATUS_COLORS[p_status.status]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        tag = f"ID:{tr.track_id} {tr.category} {tr.confidence:.2f}"
        if p_status and p_status.status == "potentially_parked":
            tag += f" [PARKED {p_status.stationary_duration_sec:.1f}s]"
        elif p_status and p_status.status == "temporarily_stopped":
            tag += f" [STOP {p_status.stationary_duration_sec:.1f}s]"
        _draw_label_box(canvas, tag, (x1, max(18, y1 - 4)), color)

        if len(tr.history) >= 2:
            tail = tr.history[-20:]
            pts = np.array([(int(round(x)), int(round(y))) for _, x, y in tail], dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2)

    # Top-left HUD overlay
    if hud_lines:
        panel_h = 22 * len(hud_lines) + 14
        cv2.rectangle(canvas, (10, 10), (390, 10 + panel_h), (15, 20, 32), -1)
        cv2.rectangle(canvas, (10, 10), (390, 10 + panel_h), (255, 229, 0), 1)
        for i, text in enumerate(hud_lines):
            cv2.putText(
                canvas,
                text,
                (18, 30 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (240, 248, 255),
                1,
                cv2.LINE_AA,
            )

    return canvas


def _draw_label_box(
    canvas: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float = 0.45,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    cv2.rectangle(canvas, (x, y - th - 4), (x + tw + 6, y + baseline), color, -1)
    cv2.putText(canvas, text, (x + 3, y - 2), font, font_scale, (15, 15, 15), thickness, cv2.LINE_AA)
