"""Tests for virtual line crossing, direction awareness, and duplicate prevention."""

from src.counting.line_counter import VirtualLineCounter
from src.schemas import BBox, TrackedObject


def _trk(tid: int, frame: int, cy: float, cx: float = 200.0, cat: str = "car") -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        frame_index=frame,
        timestamp_sec=frame * 0.1,
        bbox=BBox(cx - 20, cy - 40, cx + 20, cy),  # bottom_center = (cx, cy)
        category=cat,
        confidence=0.9,
    )


def test_normal_line_crossing_and_opposite_direction():
    counter = VirtualLineCounter("main", (0, 200), (400, 200))

    # Track 1 moves downward (y=180 -> y=220) => inbound
    assert counter.update([_trk(1, 1, 180)]) == []
    ev1 = counter.update([_trk(1, 2, 220)])
    assert len(ev1) == 1
    assert ev1[0].direction == "inbound"

    # Track 2 moves upward (y=230 -> y=170) => outbound
    assert counter.update([_trk(2, 3, 230, cat="truck")]) == []
    ev2 = counter.update([_trk(2, 4, 170, cat="truck")])
    assert len(ev2) == 1
    assert ev2[0].direction == "outbound"

    assert counter.total_count == 2
    assert counter.category_counts == {"car": 1, "truck": 1}
    assert counter.direction_counts == {"inbound": 1, "outbound": 1}


def test_repeated_line_crossing_is_prevented():
    counter = VirtualLineCounter("main", (0, 200), (400, 200), prevent_duplicate=True)
    counter.update([_trk(1, 1, 190)])
    ev1 = counter.update([_trk(1, 2, 210)])  # crosses once
    ev2 = counter.update([_trk(1, 3, 195)])  # oscillates back
    ev3 = counter.update([_trk(1, 4, 215)])  # crosses again
    assert len(ev1) == 1
    assert ev2 == []
    assert ev3 == []
    assert counter.total_count == 1


def test_temporary_detection_loss_across_line():
    counter = VirtualLineCounter("main", (0, 200), (400, 200))
    counter.update([_trk(5, 1, 180)])
    # Frames 2-4 missed (empty track updates)
    counter.update([])
    counter.update([])
    # Frame 5 reappears past the line -> segment (180 -> 230) still intersects line
    ev = counter.update([_trk(5, 5, 230)])
    assert len(ev) == 1
    assert counter.total_count == 1


def test_tracking_id_change_across_line_behavior():
    counter = VirtualLineCounter("main", (0, 200), (400, 200))
    # ID 10 crosses line at frame 2
    counter.update([_trk(10, 1, 180)])
    assert len(counter.update([_trk(10, 2, 215)])) == 1
    # If an ID switch occurs AFTER crossing (ID 10 -> ID 11 both at y > 200), ID 11 does not double count
    assert counter.update([_trk(11, 3, 225)]) == []
    assert counter.update([_trk(11, 4, 240)]) == []
    assert counter.total_count == 1


def test_single_direction_a_to_b_filters_opposite_direction():
    counter = VirtualLineCounter("main", (0, 200), (400, 200), selected_direction="a_to_b")
    # Track 1: A->B (inbound, y=180 -> 220) -> counted
    # Track 2: B->A (outbound, y=220 -> 180) -> ignored for selected count, recorded in opposite_count
    counter.update([_trk(1, 1, 180, cat="car"), _trk(2, 1, 220, cat="bus")])
    evts = counter.update([_trk(1, 2, 220, cat="car"), _trk(2, 2, 180, cat="bus")])
    assert len(evts) == 1
    assert evts[0].track_id == 1
    assert evts[0].direction == "inbound"
    assert counter.total_count == 1
    assert counter.opposite_count == 1
    assert counter.category_counts == {"car": 1}
    assert counter.opposite_category_counts == {"bus": 1}

    # Repeated crossing in opposite direction does not inflate opposite_count
    counter.update([_trk(2, 3, 210, cat="bus")])
    counter.update([_trk(2, 4, 180, cat="bus")])
    assert counter.opposite_count == 1


def test_single_direction_b_to_a_filters_a_to_b():
    counter = VirtualLineCounter("main", (0, 200), (400, 200), selected_direction="b_to_a")
    counter.update([_trk(1, 1, 180, cat="car"), _trk(2, 1, 230, cat="truck")])
    evts = counter.update([_trk(1, 2, 220, cat="car"), _trk(2, 2, 170, cat="truck")])
    assert len(evts) == 1
    assert evts[0].track_id == 2
    assert evts[0].direction == "outbound"
    assert counter.total_count == 1
    assert counter.opposite_count == 1
    assert counter.category_counts == {"truck": 1}
    assert counter.opposite_category_counts == {"car": 1}


def test_invalid_counting_direction_raises():
    import pytest

    with pytest.raises(ValueError):
        VirtualLineCounter("main", (0, 200), (400, 200), selected_direction="left_only")
