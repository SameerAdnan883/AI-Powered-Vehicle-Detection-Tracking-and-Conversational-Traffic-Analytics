"""Shared data structures across detection, tracking, analytics, and database modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Ground-plane contact anchor used for line crossing and ROI containment."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def as_xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def as_tlwh(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)


@dataclass
class Detection:
    """Single frame-level vehicle detection emitted by a detector."""

    frame_index: int
    bbox: BBox
    category: str
    confidence: float
    raw_class_id: int
    raw_class_name: str


@dataclass
class TrackedObject:
    """Persistent tracked vehicle state emitted by the tracker for a single frame."""

    track_id: int
    frame_index: int
    timestamp_sec: float
    bbox: BBox
    category: str
    confidence: float
    velocity_xy: Tuple[float, float] = (0.0, 0.0)
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    history: List[Tuple[int, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class CountingEvent:
    """Record emitted when a tracked vehicle crosses a configured virtual counting line."""

    track_id: int
    category: str
    line_name: str
    direction: str  # "inbound" or "outbound" (deterministic crossing sign)
    frame_index: int
    timestamp_sec: float
    anchor_x: float
    anchor_y: float


@dataclass(frozen=True)
class ParkingStatusUpdate:
    """Parking state classification for a tracked vehicle inside a parking zone."""

    track_id: int
    category: str
    zone_name: str
    status: str  # moving | temporarily_stopped | potentially_parked | exited_region
    stationary_duration_sec: float
    frame_index: int
    timestamp_sec: float
    anchor_x: float
    anchor_y: float
    status_changed: bool = False


@dataclass(frozen=True)
class EntryExitEvent:
    """Record emitted when a tracked vehicle enters or exits a monitored zone."""

    track_id: int
    category: str
    zone_name: str
    event_type: str  # "entry" or "exit"
    movement_direction: str  # e.g., "northbound", "southbound", "eastbound", "westbound"
    frame_index: int
    timestamp_sec: float
    anchor_x: float
    anchor_y: float


@dataclass
class FrameAnalyticsSummary:
    """Per-frame combined output produced by the pipeline."""

    frame_index: int
    timestamp_sec: float
    detections: List[Detection]
    tracks: List[TrackedObject]
    new_counting_events: List[CountingEvent]
    parking_updates: List[ParkingStatusUpdate]
    new_entry_exit_events: List[EntryExitEvent]
    total_passed_by_category: Dict[str, int]
    currently_inside_count: int
    currently_parked_count: int
