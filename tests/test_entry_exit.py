"""Tests for monitored-region entry, exit, debounce, and occupancy."""

from src.entry_exit.zone_monitor import EntryExitMonitor
from src.schemas import BBox, TrackedObject


def _trk(tid: int, frame: int, cx: float, cy: float) -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        frame_index=frame,
        timestamp_sec=frame * 0.1,
        bbox=BBox(cx - 20, cy - 40, cx + 20, cy),
        category="car",
        confidence=0.9,
    )


def test_entry_exit_and_debounce():
    poly = [(100, 100), (300, 100), (300, 300), (100, 300)]
    monitor = EntryExitMonitor("intersection", poly, debounce_frames=2)

    # Outside initially
    assert monitor.update([_trk(1, 1, 50, 200)]) == []
    # Single noisy frame inside does NOT fire entry due to debounce_frames=2
    assert monitor.update([_trk(1, 2, 120, 200)]) == []
    # Second consecutive frame inside fires entry
    ev_in = monitor.update([_trk(1, 3, 150, 200)])
    assert len(ev_in) == 1
    assert ev_in[0].event_type == "entry"
    assert ev_in[0].movement_direction == "eastbound"
    assert monitor.currently_inside_count == 1

    # Stays inside -> no duplicate entry
    assert monitor.update([_trk(1, 4, 220, 200)]) == []
    assert monitor.entry_count == 1

    # Exits across 2 debounced frames
    assert monitor.update([_trk(1, 5, 320, 200)]) == []
    ev_out = monitor.update([_trk(1, 6, 350, 200)])
    assert len(ev_out) == 1
    assert ev_out[0].event_type == "exit"
    assert monitor.entry_count == 1
    assert monitor.exit_count == 1
    assert monitor.currently_inside_count == 0
