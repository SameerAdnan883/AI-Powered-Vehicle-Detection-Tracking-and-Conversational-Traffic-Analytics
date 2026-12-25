"""Monitored region entry, exit, direction, and live occupancy detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import cv2
import numpy as np

from src.schemas import EntryExitEvent, TrackedObject


def classify_movement_direction(dx: float, dy: float, min_norm: float = 2.0) -> str:
    """Convert displacement vector (dx, dy) in image coordinates to compass direction."""
    if abs(dx) < min_norm and abs(dy) < min_norm:
        return "stationary"
    if abs(dx) >= abs(dy):
        return "eastbound" if dx > 0 else "westbound"
    # Image y grows downward
    return "southbound" if dy > 0 else "northbound"


@dataclass
class _OccupancyMemory:
    confirmed_inside: bool = False
    pending_state: bool = False
    pending_streak: int = 0
    last_anchor: Tuple[float, float] = (0.0, 0.0)
    last_seen_frame: int = 0


class EntryExitMonitor:
    """Tracks entry and exit boundary transitions for a configured monitored ROI."""

    def __init__(
        self,
        zone_name: str,
        polygon: Sequence[Tuple[int, int]],
        debounce_frames: int = 2,
    ) -> None:
        if len(polygon) < 3:
            raise ValueError("Monitored zone polygon must have at least 3 vertices")
        self.zone_name = zone_name
        self.polygon = np.array(polygon, dtype=np.int32)
        self.debounce_frames = max(1, debounce_frames)

        self._states: Dict[int, _OccupancyMemory] = {}
        self._events: List[EntryExitEvent] = []
        self._entry_count = 0
        self._exit_count = 0

    def update(self, tracks: Sequence[TrackedObject]) -> List[EntryExitEvent]:
        """Process tracked vehicles and emit validated entry/exit events."""
        new_events: List[EntryExitEvent] = []

        for tr in tracks:
            ax, ay = tr.bbox.bottom_center
            is_inside = cv2.pointPolygonTest(self.polygon, (float(ax), float(ay)), False) >= 0

            mem = self._states.get(tr.track_id)
            if mem is None:
                mem = _OccupancyMemory(
                    confirmed_inside=False,
                    pending_state=is_inside,
                    pending_streak=1,
                    last_anchor=(ax, ay),
                    last_seen_frame=tr.frame_index,
                )
                self._states[tr.track_id] = mem
                if is_inside and self.debounce_frames == 1:
                    evt = self._emit(tr, "entry", ax, ay, tr.velocity_xy)
                    mem.confirmed_inside = True
                    new_events.append(evt)
                continue

            dx = ax - mem.last_anchor[0]
            dy = ay - mem.last_anchor[1]
            mem.last_anchor = (ax, ay)
            mem.last_seen_frame = tr.frame_index

            if is_inside == mem.confirmed_inside:
                mem.pending_state = is_inside
                mem.pending_streak = 0
                continue

            if mem.pending_state == is_inside:
                mem.pending_streak += 1
            else:
                mem.pending_state = is_inside
                mem.pending_streak = 1

            if mem.pending_streak >= self.debounce_frames:
                event_type = "entry" if is_inside else "exit"
                evt = self._emit(tr, event_type, ax, ay, (dx, dy))
                mem.confirmed_inside = is_inside
                mem.pending_streak = 0
                new_events.append(evt)

        return new_events

    def _emit(
        self,
        tr: TrackedObject,
        event_type: str,
        ax: float,
        ay: float,
        delta_xy: Tuple[float, float],
    ) -> EntryExitEvent:
        direction = classify_movement_direction(delta_xy[0], delta_xy[1])
        if direction == "stationary":
            direction = classify_movement_direction(tr.velocity_xy[0], tr.velocity_xy[1])

        event = EntryExitEvent(
            track_id=tr.track_id,
            category=tr.category,
            zone_name=self.zone_name,
            event_type=event_type,
            movement_direction=direction,
            frame_index=tr.frame_index,
            timestamp_sec=tr.timestamp_sec,
            anchor_x=ax,
            anchor_y=ay,
        )
        self._events.append(event)
        if event_type == "entry":
            self._entry_count += 1
        else:
            self._exit_count += 1
        return event

    @property
    def entry_count(self) -> int:
        return self._entry_count

    @property
    def exit_count(self) -> int:
        return self._exit_count

    @property
    def currently_inside_ids(self) -> Set[int]:
        return {tid for tid, mem in self._states.items() if mem.confirmed_inside}

    @property
    def currently_inside_count(self) -> int:
        return len(self.currently_inside_ids)

    @property
    def events(self) -> List[EntryExitEvent]:
        return list(self._events)
