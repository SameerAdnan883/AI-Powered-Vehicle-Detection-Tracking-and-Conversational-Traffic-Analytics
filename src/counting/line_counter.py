"""Direction-aware virtual line vehicle counting with single-direction selection."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Set, Tuple

from src.schemas import CountingEvent, TrackedObject

Point = Tuple[float, float]

VALID_COUNTING_DIRECTIONS: Set[str] = {"both", "a_to_b", "b_to_a"}

DIRECTION_DISPLAY_LABELS: Dict[str, str] = {
    "a_to_b": "Direction A -> B",
    "b_to_a": "Direction B -> A",
    "both": "Both Directions",
}


def _orientation(a: Point, b: Point, p: Point) -> float:
    """Signed 2D cross product (B - A) x (P - A)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point, eps: float = 1e-6) -> bool:
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point, eps: float = 1e-6) -> bool:
    """Return True if finite segment p1->p2 intersects finite segment q1->q2."""
    o1 = _orientation(q1, q2, p1)
    o2 = _orientation(q1, q2, p2)
    o3 = _orientation(p1, p2, q1)
    o4 = _orientation(p1, p2, q2)

    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
        o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
    ):
        return True

    if abs(o1) <= eps and _on_segment(q1, q2, p1, eps):
        return True
    if abs(o2) <= eps and _on_segment(q1, q2, p2, eps):
        return True
    if abs(o3) <= eps and _on_segment(p1, p2, q1, eps):
        return True
    if abs(o4) <= eps and _on_segment(p1, p2, q2, eps):
        return True
    return False


class VirtualLineCounter:
    """Counts tracked vehicles crossing a directed virtual line segment.

    Supports filtering by a single selected crossing direction:
    - "a_to_b": negative-to-positive side of directed vector A -> B (inbound)
    - "b_to_a": positive-to-negative side of directed vector A -> B (outbound)
    - "both": counts both directions (default backward-compatible behavior)
    Opposite-direction crossings are tracked separately as informational metrics
    without polluting the primary selected-direction count.
    """

    def __init__(
        self,
        line_name: str,
        line_start: Point,
        line_end: Point,
        prevent_duplicate: bool = True,
        selected_direction: str = "both",
    ) -> None:
        norm_dir = selected_direction.lower().strip()
        if norm_dir not in VALID_COUNTING_DIRECTIONS:
            raise ValueError(
                f"Invalid selected_direction '{selected_direction}'. "
                f"Expected one of {sorted(VALID_COUNTING_DIRECTIONS)}."
            )

        self.line_name = line_name
        self.line_start = (float(line_start[0]), float(line_start[1]))
        self.line_end = (float(line_end[0]), float(line_end[1]))
        self.prevent_duplicate = prevent_duplicate
        self.selected_direction = norm_dir

        self._prev_anchor: Dict[int, Point] = {}
        self._counted_tracks: Dict[int, str] = {}
        self._opposite_tracks: Dict[int, str] = {}
        self._category_counts: Counter = Counter()
        self._direction_counts: Counter = Counter()
        self._opposite_category_counts: Counter = Counter()
        self._events: List[CountingEvent] = []
        self._opposite_events: List[CountingEvent] = []

    def _matches_selected_direction(self, crossing_direction: str) -> bool:
        if self.selected_direction == "both":
            return True
        if self.selected_direction == "a_to_b":
            return crossing_direction == "inbound"
        return crossing_direction == "outbound"

    def update(self, tracks: Sequence[TrackedObject]) -> List[CountingEvent]:
        """Evaluate tracked objects against the virtual line and return selected-direction events."""
        new_events: List[CountingEvent] = []

        for tr in tracks:
            curr_pt = tr.bbox.bottom_center
            prev_pt = self._prev_anchor.get(tr.track_id)

            # Always advance anchor so tracks stay up-to-date even after counting
            self._prev_anchor[tr.track_id] = curr_pt

            if prev_pt is None:
                if len(tr.history) >= 2:
                    prev_pt = (tr.history[-2][1], tr.history[-2][2])
                else:
                    continue

            if prev_pt == curr_pt:
                continue

            if not segments_intersect(prev_pt, curr_pt, self.line_start, self.line_end):
                continue

            o_prev = _orientation(self.line_start, self.line_end, prev_pt)
            o_curr = _orientation(self.line_start, self.line_end, curr_pt)

            if o_prev < 0 and o_curr >= 0:
                direction = "inbound"
            elif o_prev > 0 and o_curr <= 0:
                direction = "outbound"
            else:
                direction = "inbound" if o_curr >= o_prev else "outbound"

            event = CountingEvent(
                track_id=tr.track_id,
                category=tr.category,
                line_name=self.line_name,
                direction=direction,
                frame_index=tr.frame_index,
                timestamp_sec=tr.timestamp_sec,
                anchor_x=curr_pt[0],
                anchor_y=curr_pt[1],
            )

            if self._matches_selected_direction(direction):
                if self.prevent_duplicate and tr.track_id in self._counted_tracks:
                    continue
                self._counted_tracks[tr.track_id] = direction
                self._category_counts[tr.category] += 1
                self._direction_counts[direction] += 1
                self._events.append(event)
                new_events.append(event)
            else:
                if self.prevent_duplicate and tr.track_id in self._opposite_tracks:
                    continue
                self._opposite_tracks[tr.track_id] = direction
                self._opposite_category_counts[tr.category] += 1
                self._opposite_events.append(event)

        return new_events

    @property
    def total_count(self) -> int:
        return len(self._events)

    @property
    def opposite_count(self) -> int:
        return len(self._opposite_events)

    @property
    def category_counts(self) -> Dict[str, int]:
        return dict(self._category_counts)

    @property
    def opposite_category_counts(self) -> Dict[str, int]:
        return dict(self._opposite_category_counts)

    @property
    def direction_counts(self) -> Dict[str, int]:
        return dict(self._direction_counts)

    @property
    def events(self) -> List[CountingEvent]:
        return list(self._events)

    @property
    def opposite_events(self) -> List[CountingEvent]:
        return list(self._opposite_events)
