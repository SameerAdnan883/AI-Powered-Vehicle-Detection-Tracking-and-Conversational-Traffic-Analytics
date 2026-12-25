"""Deterministic Streamlit session-state management for the interactive counting line.

Separates:
- scene_line_initial: default coordinates
- scene_line_current: active user-edited coordinates
- scene_line_committed: last coordinates committed to TrafficPipeline
"""

from __future__ import annotations

from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

from src.components.counting_line_canvas.geometry import clamp01

Point = Tuple[float, float]
LineEndpoints = Tuple[Point, Point]

DEFAULT_COUNTING_LINE: LineEndpoints = ((0.05, 0.58), (0.95, 0.58))
DIAGONAL_PRESET_LINE: LineEndpoints = ((0.12, 0.72), (0.88, 0.42))

ZONE_PALETTE_HEX: Tuple[str, ...] = (
    "#f59e0b",  # Amber Gold
    "#ec4899",  # Magenta Pink
    "#a855f7",  # Violet Purple
    "#f97316",  # Tangerine Orange
    "#38bdf8",  # Sky Blue
    "#eab308",  # Warm Yellow
    "#fb7185",  # Coral Rose
    "#2dd4bf",  # Teal
)

ZONE_PALETTE_BGR: Tuple[Tuple[int, int, int], ...] = (
    (11, 158, 245),
    (153, 72, 236),
    (247, 85, 168),
    (22, 115, 249),
    (248, 189, 56),
    (8, 179, 234),
    (133, 113, 251),
    (191, 212, 45),
)


def init_parking_zones_state(state: MutableMapping[str, Any]) -> None:
    """Initialize multi-zone parking session keys without overwriting user edits."""
    if "scene_parking_zones" not in state or state["scene_parking_zones"] is None:
        state["scene_parking_zones"] = []
    if "scene_selected_zone_id" not in state:
        state["scene_selected_zone_id"] = None
    if "scene_zone_next_num" not in state:
        state["scene_zone_next_num"] = 1


def normalize_rect_bounds(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    min_span: float = 0.01,
) -> Tuple[float, float, float, float]:
    """Normalize rectangle coordinates to ordered [0.0, 1.0] (x1 < x2, y1 < y2)."""
    nx1 = clamp01(min(x1, x2))
    ny1 = clamp01(min(y1, y2))
    nx2 = clamp01(max(x1, x2))
    ny2 = clamp01(max(y1, y2))
    if nx2 - nx1 < min_span:
        if nx1 + min_span <= 1.0:
            nx2 = nx1 + min_span
        else:
            nx1 = max(0.0, 1.0 - min_span)
            nx2 = 1.0
    if ny2 - ny1 < min_span:
        if ny1 + min_span <= 1.0:
            ny2 = ny1 + min_span
        else:
            ny1 = max(0.0, 1.0 - min_span)
            ny2 = 1.0
    return (round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4))


def _ensure_unique_zone_name(
    desired: str,
    existing_zones: Sequence[Dict[str, Any]],
    ignore_zone_id: Optional[str] = None,
) -> str:
    base = desired.strip() or "Zone"
    used = {
        str(z.get("name", "")).strip()
        for z in existing_zones
        if z.get("id") != ignore_zone_id
    }
    if base not in used:
        return base
    suffix = 2
    while f"{base} ({suffix})" in used:
        suffix += 1
    return f"{base} ({suffix})"


def add_parking_zone(
    state: MutableMapping[str, Any],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    name: Optional[str] = None,
    bump_epoch: bool = True,
) -> Dict[str, Any]:
    """Create a new rectangular parking zone with automatic naming and distinct color."""
    init_parking_zones_state(state)
    zones = list(state["scene_parking_zones"])
    rx1, ry1, rx2, ry2 = normalize_rect_bounds(x1, y1, x2, y2)

    next_num = int(state.get("scene_zone_next_num", 1))
    used_ids = {str(z.get("id")) for z in zones}
    while f"zone_{next_num}" in used_ids:
        next_num += 1

    raw_name = name.strip() if name else f"Zone {next_num}"
    unique_name = _ensure_unique_zone_name(raw_name, zones)
    color = ZONE_PALETTE_HEX[(next_num - 1) % len(ZONE_PALETTE_HEX)]

    zone = {
        "id": f"zone_{next_num}",
        "name": unique_name,
        "x1": rx1,
        "y1": ry1,
        "x2": rx2,
        "y2": ry2,
        "color": color,
    }
    zones.append(zone)
    state["scene_parking_zones"] = zones
    state["scene_selected_zone_id"] = zone["id"]
    state["scene_zone_next_num"] = next_num + 1
    if bump_epoch:
        state["scene_line_epoch"] = int(state.get("scene_line_epoch", 0)) + 1
        state["scene_line_ack_event_id"] = None
    return zone


def update_parking_zone_rect(
    state: MutableMapping[str, Any],
    zone_id: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    bump_epoch: bool = True,
) -> bool:
    """Update a zone's normalized bounding coordinates while preserving name and color."""
    init_parking_zones_state(state)
    rx1, ry1, rx2, ry2 = normalize_rect_bounds(x1, y1, x2, y2)
    updated = False
    new_zones: List[Dict[str, Any]] = []
    for z in state["scene_parking_zones"]:
        if z.get("id") == zone_id:
            nz = dict(z)
            nz["x1"], nz["y1"], nz["x2"], nz["y2"] = rx1, ry1, rx2, ry2
            new_zones.append(nz)
            updated = True
        else:
            new_zones.append(z)
    if updated:
        state["scene_parking_zones"] = new_zones
        if bump_epoch:
            state["scene_line_epoch"] = int(state.get("scene_line_epoch", 0)) + 1
            state["scene_line_ack_event_id"] = None
    return updated


def rename_parking_zone(
    state: MutableMapping[str, Any],
    zone_id: str,
    new_name: str,
    bump_epoch: bool = True,
) -> bool:
    """Rename a parking zone safely while avoiding duplicate zone names."""
    init_parking_zones_state(state)
    zones = list(state["scene_parking_zones"])
    unique_name = _ensure_unique_zone_name(new_name, zones, ignore_zone_id=zone_id)
    changed = False
    out: List[Dict[str, Any]] = []
    for z in zones:
        if z.get("id") == zone_id:
            nz = dict(z)
            if nz.get("name") != unique_name:
                changed = True
            nz["name"] = unique_name
            out.append(nz)
        else:
            out.append(z)
    if changed:
        state["scene_parking_zones"] = out
        if bump_epoch:
            state["scene_line_epoch"] = int(state.get("scene_line_epoch", 0)) + 1
            state["scene_line_ack_event_id"] = None
    return changed


def delete_parking_zone(
    state: MutableMapping[str, Any],
    zone_id: str,
    bump_epoch: bool = True,
) -> bool:
    """Delete a single parking zone by ID."""
    init_parking_zones_state(state)
    before = list(state["scene_parking_zones"])
    after = [z for z in before if z.get("id") != zone_id]
    if len(after) == len(before):
        return False
    state["scene_parking_zones"] = after
    if state.get("scene_selected_zone_id") == zone_id:
        state["scene_selected_zone_id"] = after[-1]["id"] if after else None
    if bump_epoch:
        state["scene_line_epoch"] = int(state.get("scene_line_epoch", 0)) + 1
        state["scene_line_ack_event_id"] = None
    return True


def clear_parking_zones(
    state: MutableMapping[str, Any],
    bump_epoch: bool = True,
) -> None:
    """Remove all parking zones and reset sequential zone numbering."""
    init_parking_zones_state(state)
    state["scene_parking_zones"] = []
    state["scene_selected_zone_id"] = None
    state["scene_zone_next_num"] = 1
    if bump_epoch:
        state["scene_line_epoch"] = int(state.get("scene_line_epoch", 0)) + 1
        state["scene_line_ack_event_id"] = None


def zones_to_config_polygons(
    zones: Sequence[Dict[str, Any]],
) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """Convert stored normalized zone dicts into SceneAnalyticsConfig polygons."""
    result: List[Tuple[str, List[Tuple[float, float]]]] = []
    for z in zones:
        name = str(z.get("name", "Zone")).strip() or "Zone"
        x1 = clamp01(float(z["x1"]))
        y1 = clamp01(float(z["y1"]))
        x2 = clamp01(float(z["x2"]))
        y2 = clamp01(float(z["y2"]))
        rx1, ry1, rx2, ry2 = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        poly = [(rx1, ry1), (rx2, ry1), (rx2, ry2), (rx1, ry2)]
        result.append((name, poly))
    return result


def init_line_state(
    state: MutableMapping[str, Any],
    source_id: str = "",
) -> None:
    """Initialize counting-line and parking-zone state keys without overwriting edits."""
    if "scene_line_initial" not in state:
        state["scene_line_initial"] = DEFAULT_COUNTING_LINE
    if "scene_line_current" not in state:
        state["scene_line_current"] = state["scene_line_initial"]
    if "scene_line_committed" not in state:
        state["scene_line_committed"] = None
    if "scene_line_source" not in state:
        state["scene_line_source"] = source_id
    if "scene_line_epoch" not in state:
        state["scene_line_epoch"] = 0
    if "scene_line_ack_event_id" not in state:
        state["scene_line_ack_event_id"] = None
    if "scene_line_processed_events" not in state:
        state["scene_line_processed_events"] = []

    init_parking_zones_state(state)

    a, b = state["scene_line_current"]
    state["scene_line_ax"] = float(a[0])
    state["scene_line_ay"] = float(a[1])
    state["scene_line_bx"] = float(b[0])
    state["scene_line_by"] = float(b[1])


def sync_video_source_line(
    state: MutableMapping[str, Any],
    new_source_id: Optional[str],
) -> bool:
    """Reset line & parking zones ONLY when switching from one selected video to another."""
    init_line_state(state, source_id=new_source_id or "")
    normalized_new = (new_source_id or "").strip()
    prev_source = (state.get("scene_line_source") or "").strip()

    if not normalized_new:
        return False
    if not prev_source:
        state["scene_line_source"] = normalized_new
        return False
    if normalized_new == prev_source:
        return False

    state["scene_line_source"] = normalized_new
    clear_parking_zones(state, bump_epoch=False)
    reset_line_state(state)
    return True


def set_current_line(
    state: MutableMapping[str, Any],
    point_a: Point,
    point_b: Point,
    bump_epoch: bool = False,
) -> LineEndpoints:
    """Update current user-selected counting line in session state."""
    a = (round(clamp01(point_a[0]), 4), round(clamp01(point_a[1]), 4))
    b = (round(clamp01(point_b[0]), 4), round(clamp01(point_b[1]), 4))
    state["scene_line_current"] = (a, b)
    state["scene_line_ax"] = a[0]
    state["scene_line_ay"] = a[1]
    state["scene_line_bx"] = b[0]
    state["scene_line_by"] = b[1]
    if bump_epoch:
        state["scene_line_epoch"] = int(state.get("scene_line_epoch", 0)) + 1
        state["scene_line_ack_event_id"] = None
    return (a, b)


def reset_line_state(state: MutableMapping[str, Any]) -> LineEndpoints:
    """Explicitly reset the counting line to initial defaults and bump epoch."""
    init_line_state(state)
    a, b = state["scene_line_initial"]
    return set_current_line(state, a, b, bump_epoch=True)


def commit_line_state(state: MutableMapping[str, Any]) -> LineEndpoints:
    """Record the latest user-edited line as committed before running the pipeline."""
    init_line_state(state)
    current = state["scene_line_current"]
    state["scene_line_committed"] = current
    return current


def apply_canvas_event(
    state: MutableMapping[str, Any],
    canvas_val: Any,
) -> bool:
    """Apply a fresh component interaction payload while rejecting stale/duplicate events.

    Supports both counting-line payloads and multi-zone parking ROI payloads.
    Returns True only when valid new state was applied.
    """
    if not isinstance(canvas_val, dict):
        return False
    if "event_id" not in canvas_val:
        return False

    init_line_state(state)

    event_id = str(canvas_val["event_id"])
    event_epoch = int(canvas_val.get("epoch", 0))
    current_epoch = int(state.get("scene_line_epoch", 0))

    # Reject delayed payloads emitted before an explicit reset or video/zone update
    if event_epoch != current_epoch:
        return False

    processed = list(state.get("scene_line_processed_events") or [])
    if event_id in processed:
        return False

    changed = False
    target = str(canvas_val.get("interaction_target", "line"))

    if target == "zone" or "parking_zones" in canvas_val:
        raw_zones = canvas_val.get("parking_zones")
        if isinstance(raw_zones, list):
            existing_by_id = {
                str(z.get("id")): z for z in (state.get("scene_parking_zones") or [])
            }
            next_num = int(state.get("scene_zone_next_num", 1))
            sanitized: List[Dict[str, Any]] = []
            for z in raw_zones:
                if not isinstance(z, dict):
                    continue
                if not all(k in z for k in ("x1", "y1", "x2", "y2")):
                    continue
                zid = str(z.get("id") or f"zone_{next_num}")
                prev_z = existing_by_id.get(zid)
                rx1, ry1, rx2, ry2 = normalize_rect_bounds(
                    float(z["x1"]), float(z["y1"]), float(z["x2"]), float(z["y2"])
                )
                if prev_z is not None:
                    z_name = str(prev_z["name"])
                    z_color = str(prev_z["color"])
                else:
                    # Ensure auto-numbered sequential naming & distinguishable palette color
                    while any(str(ex.get("id")) == f"zone_{next_num}" for ex in sanitized):
                        next_num += 1
                    zid = str(z.get("id") or f"zone_{next_num}")
                    desired_name = str(z.get("name") or f"Zone {next_num}")
                    z_name = _ensure_unique_zone_name(desired_name, sanitized)
                    z_color = str(
                        z.get("color") or ZONE_PALETTE_HEX[(next_num - 1) % len(ZONE_PALETTE_HEX)]
                    )
                    next_num += 1
                sanitized.append(
                    {
                        "id": zid,
                        "name": z_name,
                        "x1": rx1,
                        "y1": ry1,
                        "x2": rx2,
                        "y2": ry2,
                        "color": z_color,
                    }
                )
            state["scene_parking_zones"] = sanitized
            state["scene_zone_next_num"] = max(next_num, len(sanitized) + 1)
            if "selected_zone_id" in canvas_val:
                sel = canvas_val["selected_zone_id"]
                valid_ids = {z["id"] for z in sanitized}
                state["scene_selected_zone_id"] = sel if sel in valid_ids else None
            changed = True

    if all(k in canvas_val for k in ("ax", "ay", "bx", "by")) and target != "zone":
        ax = clamp01(float(canvas_val["ax"]))
        ay = clamp01(float(canvas_val["ay"]))
        bx = clamp01(float(canvas_val["bx"]))
        by = clamp01(float(canvas_val["by"]))
        if abs(bx - ax) >= 1e-4 or abs(by - ay) >= 1e-4:
            set_current_line(state, (ax, ay), (bx, by), bump_epoch=False)
            changed = True

    if not changed:
        return False

    state["scene_line_ack_event_id"] = event_id
    processed.append(event_id)
    state["scene_line_processed_events"] = processed[-50:]
    return True
