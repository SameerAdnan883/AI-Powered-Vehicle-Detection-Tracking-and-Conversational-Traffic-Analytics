"""Deterministic database-backed vehicle activity analytics service."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select

from src.database.connection import DatabaseManager
from src.database.models import (
    CountingEventRecord,
    DetectionRecord,
    EntryExitEventRecord,
    ParkingEventRecord,
    VehicleRecord,
    VideoSession,
)


class TrafficAnalyticsService:
    """Computes deterministic traffic metrics directly from stored database records."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def get_latest_session_id(self) -> Optional[int]:
        with self.db_manager.session_scope() as db:
            stmt = select(VideoSession.id).order_by(VideoSession.id.desc()).limit(1)
            return db.scalar(stmt)

    def list_sessions_summary(self) -> List[Dict[str, Any]]:
        with self.db_manager.session_scope() as db:
            sessions = db.scalars(
                select(VideoSession).order_by(VideoSession.id.desc())
            ).all()
            return [
                {
                    "session_id": s.id,
                    "session_name": s.session_name,
                    "video_path": s.video_path,
                    "status": s.status,
                    "fps": s.fps,
                    "resolution": f"{s.width}x{s.height}",
                    "processed_frames": s.processed_frames,
                    "total_frames": s.total_frames,
                    "detector_model": s.detector_model,
                    "created_at": s.created_at.isoformat() if s.created_at else None,
                }
                for s in sessions
            ]

    def get_session_analytics(self, session_id: Optional[int] = None) -> Dict[str, Any]:
        """Compute full analytics dictionary for a processed session without touching video."""
        target_id = session_id if session_id is not None else self.get_latest_session_id()
        if target_id is None:
            return {"available": False, "reason": "No processed video sessions found in database."}

        with self.db_manager.session_scope() as db:
            session = db.get(VideoSession, target_id)
            if session is None:
                return {"available": False, "reason": f"Session ID {target_id} does not exist."}

            try:
                config_data = json.loads(session.config_json or "{}")
            except json.JSONDecodeError:
                config_data = {}

            # 1. Unique tracked vehicles & frame detections
            vehicles = db.scalars(
                select(VehicleRecord).where(VehicleRecord.session_id == target_id)
            ).all()
            detected_by_cat = Counter(v.primary_category for v in vehicles)
            total_unique_vehicles = len(vehicles)

            total_frame_detections = int(
                db.scalar(
                    select(func.count(DetectionRecord.id)).where(
                        DetectionRecord.session_id == target_id
                    )
                )
                or 0
            )

            # 2. Virtual line counting events
            counting_events = db.scalars(
                select(CountingEventRecord).where(
                    CountingEventRecord.session_id == target_id
                )
            ).all()
            passed_by_cat = Counter(e.category for e in counting_events)
            passed_by_dir = Counter(e.direction for e in counting_events)
            total_passed = len(counting_events)

            # 3. Parking status (derived from each vehicle's latest status per zone)
            parking_events = db.scalars(
                select(ParkingEventRecord)
                .where(ParkingEventRecord.session_id == target_id)
                .order_by(ParkingEventRecord.frame_index.asc(), ParkingEventRecord.id.asc())
            ).all()
            latest_parking: Dict[tuple[str, int], ParkingEventRecord] = {}
            for pe in parking_events:
                latest_parking[(pe.zone_name, pe.track_id)] = pe

            parked_vehicles = [
                {
                    "track_id": pe.track_id,
                    "category": pe.category,
                    "zone_name": pe.zone_name,
                    "stationary_duration_sec": round(pe.stationary_duration_sec, 2),
                    "last_frame": pe.frame_index,
                }
                for pe in latest_parking.values()
                if pe.status == "potentially_parked"
            ]
            stopped_vehicles = [
                {
                    "track_id": pe.track_id,
                    "category": pe.category,
                    "zone_name": pe.zone_name,
                    "stationary_duration_sec": round(pe.stationary_duration_sec, 2),
                }
                for pe in latest_parking.values()
                if pe.status == "temporarily_stopped"
            ]
            parked_by_cat = Counter(p["category"] for p in parked_vehicles)

            # 4. Entry & exit events
            ee_events = db.scalars(
                select(EntryExitEventRecord)
                .where(EntryExitEventRecord.session_id == target_id)
                .order_by(EntryExitEventRecord.frame_index.asc(), EntryExitEventRecord.id.asc())
            ).all()
            total_entries = sum(1 for e in ee_events if e.event_type == "entry")
            total_exits = sum(1 for e in ee_events if e.event_type == "exit")
            latest_ee_by_track: Dict[int, EntryExitEventRecord] = {}
            for e in ee_events:
                latest_ee_by_track[e.track_id] = e
            currently_inside_tracks = [
                {
                    "track_id": e.track_id,
                    "category": e.category,
                    "entered_at_sec": round(e.timestamp_sec, 2),
                    "direction": e.movement_direction,
                }
                for e in latest_ee_by_track.values()
                if e.event_type == "entry"
            ]

            most_freq_detected = (
                detected_by_cat.most_common(1)[0] if detected_by_cat else (None, 0)
            )
            most_freq_passed = (
                passed_by_cat.most_common(1)[0] if passed_by_cat else (None, 0)
            )

            class_mapping_mode = config_data.get("class_mapping_mode", "coco")
            supports_van = class_mapping_mode in {"detrac", "ua-detrac", "custom"}
            selected_direction = config_data.get("selected_direction", "both")
            direction_labels = {
                "a_to_b": "Direction A -> B",
                "b_to_a": "Direction B -> A",
                "both": "Both Directions",
            }
            opposite_count = int(config_data.get("opposite_direction_count", 0))
            opposite_by_cat = config_data.get("opposite_by_category", {})
            source_type = config_data.get("source_type", "file")

            return {
                "available": True,
                "session_id": session.id,
                "session_name": session.session_name,
                "video_path": session.video_path,
                "source_type": source_type,
                "status": session.status,
                "resolution": f"{session.width}x{session.height}",
                "fps": session.fps,
                "processed_frames": session.processed_frames,
                "detector_model": session.detector_model,
                "class_mapping_mode": class_mapping_mode,
                "supports_van_class": supports_van,
                "selected_direction": selected_direction,
                "selected_direction_label": direction_labels.get(
                    selected_direction, selected_direction
                ),
                "opposite_direction_count": opposite_count,
                "opposite_by_category": opposite_by_cat,
                "session_config": config_data,
                "van_note": (
                    None
                    if supports_van
                    else "Active COCO detector maps cars/trucks/buses; vans are not separated by COCO weights."
                ),
                "total_vehicles_detected": total_unique_vehicles,
                "total_frame_detections": total_frame_detections,
                "detected_by_category": dict(detected_by_cat),
                "total_vehicles_passed": total_passed,
                "cars_passed": passed_by_cat.get("car", 0),
                "trucks_passed": passed_by_cat.get("truck", 0),
                "buses_passed": passed_by_cat.get("bus", 0),
                "vans_passed": passed_by_cat.get("van", 0),
                "motorcycles_passed": passed_by_cat.get("motorcycle", 0),
                "bicycles_passed": passed_by_cat.get("bicycle", 0),
                "passed_by_category": dict(passed_by_cat),
                "passed_by_direction": dict(passed_by_dir),
                "currently_parked_count": len(parked_vehicles),
                "currently_parked_by_category": dict(parked_by_cat),
                "currently_parked_vehicles": parked_vehicles,
                "temporarily_stopped_count": len(stopped_vehicles),
                "total_entries": total_entries,
                "total_exits": total_exits,
                "vehicles_currently_inside": len(currently_inside_tracks),
                "entry_exit_difference": total_entries - total_exits,
                "currently_inside_vehicles": currently_inside_tracks,
                "most_frequent_detected_category": most_freq_detected[0],
                "most_frequent_detected_count": most_freq_detected[1],
                "most_frequent_passed_category": most_freq_passed[0],
                "most_frequent_passed_count": most_freq_passed[1],
            }
