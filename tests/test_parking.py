"""Tests for temporal + ROI-based parking classification."""

from src.parking.detector import ParkingDetector
from src.schemas import BBox, TrackedObject


def _trk(tid: int, frame: int, ts: float, cx: float, cy: float) -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        frame_index=frame,
        timestamp_sec=ts,
        bbox=BBox(cx - 20, cy - 40, cx + 20, cy),
        category="car",
        confidence=0.9,
    )


def test_parking_lifecycle_moving_stopped_parked_exited():
    zone = [("lot_a", [(0, 0), (200, 0), (200, 200), (0, 200)])]
    detector = ParkingDetector(
        parking_zones=zone,
        stationary_radius_px=10.0,
        temp_stop_sec=1.5,
        parking_threshold_sec=4.0,
    )

    # Frame 1 (t=0.0s): First frame inside -> moving (never parked in 1 frame!)
    u1 = detector.update([_trk(1, 1, 0.0, 100, 100)], frame_index=1, timestamp_sec=0.0)
    assert u1[0].status == "moving"
    assert len(detector.currently_parked_tracks()) == 0

    # Frame 2 (t=2.0s): Stationary within radius -> temporarily_stopped
    u2 = detector.update([_trk(1, 2, 2.0, 103, 101)], frame_index=2, timestamp_sec=2.0)
    assert u2[0].status == "temporarily_stopped"
    assert len(detector.currently_parked_tracks()) == 0

    # Frame 3 (t=4.5s): Stationary >= 4.0s -> potentially_parked
    u3 = detector.update([_trk(1, 3, 4.5, 102, 102)], frame_index=3, timestamp_sec=4.5)
    assert u3[0].status == "potentially_parked"
    assert len(detector.currently_parked_tracks()) == 1

    # Frame 4 (t=6.0s): Drives outside zone -> exited_region
    u4 = detector.update([_trk(1, 4, 6.0, 260, 100)], frame_index=4, timestamp_sec=6.0)
    assert u4[0].status == "exited_region"
    assert len(detector.currently_parked_tracks()) == 0


def test_moving_vehicle_in_parking_zone_never_marked_parked():
    zone = [("lot_a", [(0, 0), (500, 0), (500, 500), (0, 500)])]
    detector = ParkingDetector(zone, stationary_radius_px=10.0, temp_stop_sec=1.0, parking_threshold_sec=2.0)
    for f in range(1, 10):
        upds = detector.update([_trk(2, f, f * 1.0, 50 + f * 25, 100)], f, f * 1.0)
        assert upds[0].status == "moving"
    assert len(detector.currently_parked_tracks()) == 0
