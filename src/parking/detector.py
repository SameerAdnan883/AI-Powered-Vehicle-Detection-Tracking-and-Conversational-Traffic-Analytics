"""Configurable temporal + ROI-based parking detection module.

Surveillance Limitation Note:
Monocular CCTV video can observe vehicle location and stationary dwell time,
but cannot verify engine state, driver presence, or parking regulations.
Accordingly, prolonged stationary presence inside a configured parking zone is
classified conservatively as 'potentially_parked'.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import cv2
import numpy as np

from src.schemas import ParkingStatusUpdate, TrackedObject

Point = Tuple[float, float]


@dataclass
class _ZoneTrackMemory:
    status: str = "exited_region"
    ref_point: Point = (0.0, 0.0)
    stationary_start_ts: float = 0.0
    stationary_duration_sec: float = 0.0
    last_seen_frame: int = 0
    category: str = "car"


class ParkingDetector:
    """Tracks stationary duration inside configured parking ROIs."""

    def __init__(
        self,
        parking_zones: Sequence[Tuple[str, Sequence[Tuple[int, int]]]],
        stationary_radius_px: float = 12.0,
        temp_stop_sec: float = 1.5,
        parking_threshold_sec: float = 4.0,
        missing_grace_frames: int = 15,
    ) -> None:
        self.zones: List[Tuple[str, np.ndarray]] = [
            (name, np.array(poly, dtype=np.int32))
            for name, poly in parking_zones
            if len(poly) >= 3
        ]
        self.stationary_radius_px = stationary_radius_px
        self.temp_stop_sec = temp_stop_sec
        self.parking_threshold_sec = parking_threshold_sec
        self.missing_grace_frames = missing_grace_frames

        # (zone_name, track_id) -> _ZoneTrackMemory
        self._memories: Dict[Tuple[str, int], _ZoneTrackMemory] = {}
        # Tracks that have already emitted a 'potentially_parked' transition for a given zone
        self._parked_emitted: Set[Tuple[str, int]] = set()

    def update(
        self,
        tracks: Sequence[TrackedObject],
        frame_index: int,
        timestamp_sec: float,
    ) -> List[ParkingStatusUpdate]:
        """Update parking classification for all tracked vehicles in configured zones."""
        updates: List[ParkingStatusUpdate] = []
        active_by_id = {t.track_id: t for t in tracks}

        for zone_name, poly_np in self.zones:
            for tr in tracks:
                ax, ay = tr.bbox.bottom_center
                inside = cv2.pointPolygonTest(poly_np, (float(ax), float(ay)), False) >= 0
                key = (zone_name, tr.track_id)
                mem = self._memories.get(key)

                if not inside:
                    if mem is not None and mem.status != "exited_region":
                        prev_status = mem.status
                        mem.status = "exited_region"
                        mem.stationary_duration_sec = 0.0
                        mem.last_seen_frame = frame_index
                        updates.append(
                            ParkingStatusUpdate(
                                track_id=tr.track_id,
                                category=tr.category,
                                zone_name=zone_name,
                                status="exited_region",
                                stationary_duration_sec=0.0,
                                frame_index=frame_index,
                                timestamp_sec=timestamp_sec,
                                anchor_x=ax,
                                anchor_y=ay,
                                status_changed=(prev_status != "exited_region"),
                            )
                        )
                    continue

                # Vehicle is inside this parking zone
                if mem is None or mem.status == "exited_region":
                    mem = _ZoneTrackMemory(
                        status="moving",
                        ref_point=(ax, ay),
                        stationary_start_ts=timestamp_sec,
                        stationary_duration_sec=0.0,
                        last_seen_frame=frame_index,
                        category=tr.category,
                    )
                    self._memories[key] = mem
                    updates.append(
                        ParkingStatusUpdate(
                            track_id=tr.track_id,
                            category=tr.category,
                            zone_name=zone_name,
                            status="moving",
                            stationary_duration_sec=0.0,
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            anchor_x=ax,
                            anchor_y=ay,
                            status_changed=True,
                        )
                    )
                    continue

                prev_status = mem.status
                mem.last_seen_frame = frame_index
                mem.category = tr.category
                displacement = math.hypot(ax - mem.ref_point[0], ay - mem.ref_point[1])

                if displacement > self.stationary_radius_px:
                    mem.ref_point = (ax, ay)
                    mem.stationary_start_ts = timestamp_sec
                    mem.stationary_duration_sec = 0.0
                    new_status = "moving"
                else:
                    dwell = max(0.0, timestamp_sec - mem.stationary_start_ts)
                    mem.stationary_duration_sec = dwell
                    if dwell >= self.parking_threshold_sec:
                        new_status = "potentially_parked"
                    elif dwell >= self.temp_stop_sec:
                        new_status = "temporarily_stopped"
                    else:
                        new_status = "moving"

                mem.status = new_status
                changed = new_status != prev_status
                if new_status == "potentially_parked":
                    if key in self._parked_emitted:
                        changed = False
                    elif changed:
                        self._parked_emitted.add(key)

                updates.append(
                    ParkingStatusUpdate(
                        track_id=tr.track_id,
                        category=tr.category,
                        zone_name=zone_name,
                        status=new_status,
                        stationary_duration_sec=mem.stationary_duration_sec,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        anchor_x=ax,
                        anchor_y=ay,
                        status_changed=changed,
                    )
                )

            # Mark tracks that vanished from the video while inside a zone after grace period
            for (z_name, tid), mem in list(self._memories.items()):
                if z_name != zone_name or tid in active_by_id:
                    continue
                if mem.status != "exited_region" and (frame_index - mem.last_seen_frame) > self.missing_grace_frames:
                    mem.status = "exited_region"
                    updates.append(
                        ParkingStatusUpdate(
                            track_id=tid,
                            category=mem.category,
                            zone_name=zone_name,
                            status="exited_region",
                            stationary_duration_sec=mem.stationary_duration_sec,
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            anchor_x=mem.ref_point[0],
                            anchor_y=mem.ref_point[1],
                            status_changed=True,
                        )
                    )

        return updates

    def currently_parked_tracks(self) -> List[Tuple[str, int, str, float]]:
        """Return [(zone_name, track_id, category, stationary_duration_sec)] currently potentially_parked."""
        return [
            (zone_name, tid, mem.category, mem.stationary_duration_sec)
            for (zone_name, tid), mem in self._memories.items()
            if mem.status == "potentially_parked"
        ]
