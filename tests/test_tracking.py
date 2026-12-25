"""Tests for ByteTracker identity consistency and low-confidence recovery."""

from src.schemas import BBox, Detection
from src.tracking.bytetrack import ByteTracker


def _det(frame: int, x1: float, y1: float, w: float = 60, h: float = 40, conf: float = 0.85, cat: str = "car"):
    return Detection(
        frame_index=frame,
        bbox=BBox(x1, y1, x1 + w, y1 + h),
        category=cat,
        confidence=conf,
        raw_class_id=2,
        raw_class_name=cat,
    )


def test_bytetrack_maintains_unique_id_across_motion():
    tracker = ByteTracker(high_thresh=0.45, low_thresh=0.10, match_thresh=0.70, track_buffer_frames=10)
    ids = []
    for f in range(1, 11):
        tracks = tracker.update([_det(f, 100 + f * 6, 200)], frame_index=f, timestamp_sec=f * 0.04)
        assert len(tracks) == 1
        ids.append(tracks[0].track_id)
    assert len(set(ids)) == 1
    assert len(tracks[0].history) == 10


def test_bytetrack_recovers_low_confidence_detection_and_missed_frame():
    tracker = ByteTracker(high_thresh=0.50, low_thresh=0.10, match_thresh=0.70, track_buffer_frames=10)
    # Frame 1-3: high confidence
    t1 = tracker.update([_det(1, 100, 200, conf=0.90)], 1, 0.04)
    tid = t1[0].track_id
    tracker.update([_det(2, 106, 200, conf=0.88)], 2, 0.08)
    tracker.update([_det(3, 112, 200, conf=0.86)], 3, 0.12)

    # Frame 4: occluded low-confidence detection (0.20 < high_thresh) -> rescued in Stage 2
    t4 = tracker.update([_det(4, 118, 200, conf=0.20)], 4, 0.16)
    assert len(t4) == 1
    assert t4[0].track_id == tid

    # Frame 5: completely missed detection (0 detections)
    t5 = tracker.update([], 5, 0.20)
    assert len(t5) == 0

    # Frame 6: re-appears -> recovered from lost buffer in Stage 3 with same ID
    t6 = tracker.update([_det(6, 130, 200, conf=0.85)], 6, 0.24)
    assert len(t6) == 1
    assert t6[0].track_id == tid
