"""ByteTrack multi-object tracker implementation (Kalman Filter + two-stage IoU Hungarian)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.schemas import BBox, Detection, TrackedObject


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between boxes_a (N, 4) and boxes_b (M, 4) in xyxy format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 1e-6, inter / union, 0.0)


def _xyxy_to_z(bbox: BBox) -> np.ndarray:
    """Convert xyxy box to Kalman measurement [cx, cy, aspect_ratio, h]."""
    w = max(1.0, bbox.width)
    h = max(1.0, bbox.height)
    cx = bbox.x1 + w / 2.0
    cy = bbox.y1 + h / 2.0
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def _x_to_bbox(state: np.ndarray) -> BBox:
    """Convert Kalman state [cx, cy, aspect_ratio, h, ...] back to BBox(x1, y1, x2, y2)."""
    cx, cy, ar, h = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    h = max(1.0, h)
    w = max(1.0, ar * h)
    return BBox(x1=cx - w / 2.0, y1=cy - h / 2.0, x2=cx + w / 2.0, y2=cy + h / 2.0)


class KalmanBoxTracker:
    """Constant-velocity 8-state Kalman filter for bounding boxes."""

    def __init__(self, bbox: BBox) -> None:
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        self.P = np.eye(8, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 100.0

        self.Q = np.eye(8, dtype=np.float64) * 0.01
        self.Q[4:, 4:] *= 0.01

        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        self.x = np.zeros((8,), dtype=np.float64)
        self.x[:4] = _xyxy_to_z(bbox)

    def predict(self) -> BBox:
        """Advance state one frame forward and return predicted BBox."""
        if self.x[3] + self.x[7] <= 0:
            self.x[7] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return _x_to_bbox(self.x)

    def update(self, bbox: BBox) -> None:
        """Incorporate matched detection measurement into Kalman state."""
        z = _xyxy_to_z(bbox)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

    @property
    def bbox(self) -> BBox:
        return _x_to_bbox(self.x)

    @property
    def velocity(self) -> Tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))


@dataclass
class _TrackState:
    track_id: int
    kf: KalmanBoxTracker
    category_counts: Counter = field(default_factory=Counter)
    confidence: float = 0.0
    last_bbox: BBox = field(default_factory=lambda: BBox(0, 0, 0, 0))
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    history: List[Tuple[int, float, float]] = field(default_factory=list)

    @property
    def primary_category(self) -> str:
        return self.category_counts.most_common(1)[0][0]


class ByteTracker:
    """Two-stage IoU + Kalman Filter ByteTrack multi-object tracker."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.10,
        match_thresh: float = 0.70,
        low_match_thresh: float = 0.50,
        track_buffer_frames: int = 30,
        min_hits: int = 1,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.low_match_thresh = low_match_thresh
        self.track_buffer_frames = track_buffer_frames
        self.min_hits = min_hits

        self._next_id = 1
        self._tracks: List[_TrackState] = []

    def reset(self) -> None:
        """Reset all active/lost tracks and ID counter."""
        self._next_id = 1
        self._tracks.clear()

    def update(
        self,
        detections: Sequence[Detection],
        frame_index: int,
        timestamp_sec: float,
    ) -> List[TrackedObject]:
        """Associate frame detections with existing tracks and return active TrackedObjects."""
        # 1. Predict next state for all maintained tracks
        for tr in self._tracks:
            tr.kf.predict()
            tr.age += 1
            tr.time_since_update += 1

        # 2. Split detections into high-confidence and low-confidence tiers
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [
            d for d in detections if self.low_thresh <= d.confidence < self.high_thresh
        ]

        active_indices = [
            i for i, t in enumerate(self._tracks) if t.time_since_update <= 1
        ]
        lost_indices = [
            i for i, t in enumerate(self._tracks) if t.time_since_update > 1
        ]

        # Stage 1: Match active tracks against high-confidence detections
        matched_s1, unmatched_active, unmatched_high = self._associate(
            active_indices, high_dets, iou_threshold=1.0 - self.match_thresh
        )
        for tr_idx, det_idx in matched_s1:
            self._apply_match(self._tracks[tr_idx], high_dets[det_idx], frame_index)

        # Stage 2: Rescue remaining active tracks using low-confidence detections
        matched_s2, still_unmatched_active, _ = self._associate(
            unmatched_active, low_dets, iou_threshold=1.0 - self.low_match_thresh
        )
        for tr_idx, det_idx in matched_s2:
            self._apply_match(self._tracks[tr_idx], low_dets[det_idx], frame_index)

        # Stage 3: Recover lost tracks against leftover high-confidence detections
        rem_high_dets = [high_dets[i] for i in unmatched_high]
        matched_s3, _, unmatched_rem_high = self._associate(
            lost_indices, rem_high_dets, iou_threshold=0.25
        )
        for tr_idx, det_idx in matched_s3:
            self._apply_match(self._tracks[tr_idx], rem_high_dets[det_idx], frame_index)

        # 4. Create new tracks for remaining high-confidence detections
        for det_idx in unmatched_rem_high:
            det = rem_high_dets[det_idx]
            new_tr = _TrackState(
                track_id=self._next_id,
                kf=KalmanBoxTracker(det.bbox),
                category_counts=Counter({det.category: 1}),
                confidence=det.confidence,
                last_bbox=det.bbox,
                history=[(frame_index, *det.bbox.bottom_center)],
            )
            self._next_id += 1
            self._tracks.append(new_tr)

        # 5. Prune expired lost tracks
        self._tracks = [
            t for t in self._tracks if t.time_since_update <= self.track_buffer_frames
        ]

        # 6. Return active tracks updated on this frame
        outputs: List[TrackedObject] = []
        for tr in self._tracks:
            if tr.time_since_update == 0 and tr.hits >= self.min_hits:
                outputs.append(
                    TrackedObject(
                        track_id=tr.track_id,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        bbox=tr.last_bbox,
                        category=tr.primary_category,
                        confidence=tr.confidence,
                        velocity_xy=tr.kf.velocity,
                        age=tr.age,
                        hits=tr.hits,
                        time_since_update=tr.time_since_update,
                        history=list(tr.history),
                    )
                )
        return outputs

    def _associate(
        self,
        track_indices: List[int],
        detections: Sequence[Detection],
        iou_threshold: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Hungarian linear assignment over (1 - IoU) cost matrix."""
        if not track_indices or not detections:
            return [], list(track_indices), list(range(len(detections)))

        tr_boxes = np.array(
            [self._tracks[i].kf.bbox.as_xyxy() for i in track_indices], dtype=np.float64
        )
        det_boxes = np.array(
            [d.bbox.as_xyxy() for d in detections], dtype=np.float64
        )
        iou_mat = compute_iou_matrix(tr_boxes, det_boxes)
        cost_mat = 1.0 - iou_mat

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matched: List[Tuple[int, int]] = []
        matched_rows = set()
        matched_cols = set()

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_threshold:
                matched.append((track_indices[r], int(c)))
                matched_rows.add(r)
                matched_cols.add(int(c))

        unmatched_tracks = [
            track_indices[r] for r in range(len(track_indices)) if r not in matched_rows
        ]
        unmatched_dets = [
            c for c in range(len(detections)) if c not in matched_cols
        ]
        return matched, unmatched_tracks, unmatched_dets

    @staticmethod
    def _apply_match(tr: _TrackState, det: Detection, frame_index: int) -> None:
        tr.kf.update(det.bbox)
        tr.category_counts[det.category] += 1
        tr.confidence = det.confidence
        tr.last_bbox = det.bbox
        tr.hits += 1
        tr.time_since_update = 0
        tr.history.append((frame_index, *det.bbox.bottom_center))
