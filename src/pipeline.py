"""End-to-end vehicle detection, tracking, analytics, and DB persistence pipeline."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from src.analytics.service import TrafficAnalyticsService
from src.config import SceneAnalyticsConfig, Settings, get_settings
from src.counting.line_counter import VirtualLineCounter
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.detector import VehicleDetector
from src.detection.video_io import VideoWriter
from src.detection.video_source import BaseVideoSource, FileVideoSource
from src.detection.visualizer import draw_tracked_scene
from src.entry_exit.zone_monitor import EntryExitMonitor
from src.parking.detector import ParkingDetector
from src.tracking.bytetrack import ByteTracker


@dataclass
class PipelineRunResult:
    session_id: int
    analytics: Dict[str, Any]
    annotated_video_path: Optional[str]
    snapshot_paths: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
    processing_fps: float = 0.0
    status: str = "completed"


class TrafficPipeline:
    """Coordinates detection, tracking, counting, parking, entry/exit, and DB storage."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db_manager: Optional[DatabaseManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_manager = db_manager or DatabaseManager(self.settings.database_url)
        self.repository = TrafficRepository(self.db_manager)
        self.analytics_service = TrafficAnalyticsService(self.db_manager)
        self._detector_cache: Dict[tuple, VehicleDetector] = {}

    def get_or_create_detector(
        self,
        confidence_threshold: Optional[float] = None,
        warmup: bool = True,
    ) -> VehicleDetector:
        """Return a cached, warmed-up VehicleDetector sharing model weights across runs."""
        eff_conf = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else float(self.settings.detector_confidence)
        )
        cache_key = (
            str(self.settings.detector_model_path),
            str(self.settings.detector_device),
            str(self.settings.class_mapping_mode),
            float(self.settings.detector_iou),
        )
        detector = self._detector_cache.get(cache_key)
        if detector is None:
            detector = VehicleDetector(
                model_path=self.settings.detector_model_path,
                confidence_threshold=eff_conf,
                iou_threshold=self.settings.detector_iou,
                device=self.settings.detector_device,
                class_mapping_mode=self.settings.class_mapping_mode,
            )
            self._detector_cache[cache_key] = detector
        else:
            detector.confidence_threshold = eff_conf
        if warmup:
            detector.warmup()
        return detector

    def process_video(
        self,
        video_path: str | Path,
        session_name: Optional[str] = None,
        scene_config: Optional[SceneAnalyticsConfig] = None,
        output_video_path: Optional[str | Path] = None,
        snapshot_dir: Optional[str | Path] = "outputs",
        max_frames: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        frame_callback: Optional[Callable[[int, np.ndarray, Dict[str, Any]], None]] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        save_annotated_video: bool = True,
    ) -> PipelineRunResult:
        """Process a video file or image directory through the unified source pipeline."""
        src_path = Path(video_path)
        sess_label = session_name or src_path.stem
        source = FileVideoSource(src_path, default_fps=self.settings.video_default_fps)
        return self.process_source(
            source=source,
            session_name=sess_label,
            scene_config=scene_config,
            output_video_path=output_video_path,
            snapshot_dir=snapshot_dir,
            max_frames=max_frames,
            progress_callback=progress_callback,
            frame_callback=frame_callback,
            stop_check=stop_check,
            save_annotated_video=save_annotated_video,
        )

    def process_source(
        self,
        source: BaseVideoSource,
        session_name: Optional[str] = None,
        scene_config: Optional[SceneAnalyticsConfig] = None,
        output_video_path: Optional[str | Path] = None,
        snapshot_dir: Optional[str | Path] = "outputs",
        max_frames: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        frame_callback: Optional[Callable[[int, np.ndarray, Dict[str, Any]], None]] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        save_annotated_video: bool = True,
    ) -> PipelineRunResult:
        """Process any BaseVideoSource (file, image sequence, local camera, or IP camera)."""
        cfg = scene_config or SceneAnalyticsConfig()
        effective_max_frames = (
            self.settings.video_max_frames if max_frames is None else max_frames
        )
        sess_label = session_name or Path(source.safe_source_label).stem or source.source_type

        effective_conf = (
            cfg.detector_confidence
            if cfg.detector_confidence is not None
            else self.settings.detector_confidence
        )
        detector = self.get_or_create_detector(
            confidence_threshold=effective_conf, warmup=True
        )
        tracker = ByteTracker(
            high_thresh=self.settings.track_high_thresh,
            low_thresh=self.settings.track_low_thresh,
            match_thresh=self.settings.track_match_thresh,
            track_buffer_frames=self.settings.track_buffer_frames,
        )

        writer: Optional[VideoWriter] = None
        processed = 0
        final_status = "completed"

        try:
            meta = source.metadata
            pixel_line = cfg.to_pixel_line(meta.width, meta.height)
            pixel_parking_zones = cfg.to_pixel_parking_zones(meta.width, meta.height)
            pixel_monitored_zone = cfg.to_pixel_monitored_zone(meta.width, meta.height)

            line_counter = VirtualLineCounter(
                line_name=cfg.counting_line_name,
                line_start=pixel_line[0],
                line_end=pixel_line[1],
                selected_direction=cfg.counting_direction,
            )
            parking_detector = ParkingDetector(
                parking_zones=pixel_parking_zones,
                stationary_radius_px=cfg.parking_stationary_radius_px,
                temp_stop_sec=cfg.parking_temp_stop_sec,
                parking_threshold_sec=cfg.parking_threshold_sec,
            )
            entry_exit_monitor = EntryExitMonitor(
                zone_name=cfg.monitored_zone_name,
                polygon=pixel_monitored_zone,
                debounce_frames=cfg.entry_exit_debounce_frames,
            )

            initial_cfg = {
                "source_type": source.source_type,
                "source_identifier": source.safe_source_label,
                "class_mapping_mode": self.settings.class_mapping_mode,
                "detector_confidence": effective_conf,
                "counting_line": [pixel_line[0], pixel_line[1]],
                "counting_line_norm": [cfg.counting_line_start, cfg.counting_line_end],
                "selected_direction": cfg.counting_direction,
                "parking_threshold_sec": cfg.parking_threshold_sec,
                "parking_zones_norm": [
                    {"name": z_name, "poly": [[round(float(x), 4), round(float(y), 4)] for x, y in poly]}
                    for z_name, poly in cfg.parking_zones
                ],
                "parking_zones_count": len(cfg.parking_zones),
                "opposite_direction_count": 0,
                "opposite_by_category": {},
            }

            db_session = self.repository.create_session(
                session_name=sess_label,
                video_path=source.safe_source_label,
                width=meta.width,
                height=meta.height,
                fps=meta.fps,
                total_frames=meta.total_frames,
                detector_model=self.settings.detector_model_path,
                config=initial_cfg,
            )
            session_id = db_session.id

            out_vid_str: Optional[str] = None
            if save_annotated_video:
                out_vid_str = (
                    str(output_video_path)
                    if output_video_path is not None
                    else f"outputs/session_{session_id}_{sess_label}_annotated.mp4"
                )
                writer = VideoWriter(
                    out_vid_str,
                    meta.fps,
                    meta.width,
                    meta.height,
                    async_write=True,
                )

            snapshots: List[str] = []
            snap_frames = {15, 75, 150}
            t0 = time.perf_counter()

            try:
                with self.repository.batched_writer(
                    session_id=session_id,
                    commit_every=30,
                ) as batch_writer:
                    for frame_idx, ts_sec, frame_bgr in source.iter_frames():
                        if stop_check is not None and stop_check():
                            final_status = "stopped"
                            break
                        if effective_max_frames > 0 and frame_idx > effective_max_frames:
                            break

                        detections = detector.detect_frame(frame_bgr, frame_index=frame_idx)
                        tracks = tracker.update(
                            detections, frame_index=frame_idx, timestamp_sec=ts_sec
                        )
                        counting_evts = line_counter.update(tracks)
                        parking_upds = parking_detector.update(
                            tracks, frame_index=frame_idx, timestamp_sec=ts_sec
                        )
                        ee_evts = entry_exit_monitor.update(tracks)

                        batch_writer.write_frame(
                            frame_index=frame_idx,
                            timestamp_sec=ts_sec,
                            detections=detections,
                            tracks=tracks,
                            counting_events=counting_evts,
                            parking_updates=parking_upds,
                            entry_exit_events=ee_evts,
                        )

                        status_rank = {
                            "potentially_parked": 3,
                            "temporarily_stopped": 2,
                            "moving": 1,
                            "exited_region": 0,
                        }
                        park_map: Dict[int, Any] = {}
                        for u in parking_upds:
                            prev_u = park_map.get(u.track_id)
                            if prev_u is None or status_rank.get(u.status, 0) > status_rank.get(prev_u.status, 0):
                                park_map[u.track_id] = u
                        hud = [
                            f"Session #{session_id} | Frame {frame_idx} ({ts_sec:.1f}s)",
                            f"Active Tracks: {len(tracks)} | Passed ({cfg.counting_direction}): {line_counter.total_count}",
                            f"In Zone: {entry_exit_monitor.currently_inside_count} (In:{entry_exit_monitor.entry_count} Out:{entry_exit_monitor.exit_count})",
                            f"Parked: {len(parking_detector.currently_parked_tracks())} | Opposite Ignored: {line_counter.opposite_count}",
                        ]
                        annotated = draw_tracked_scene(
                            frame=frame_bgr,
                            tracks=tracks,
                            counting_line=pixel_line,
                            parking_zones=pixel_parking_zones,
                            monitored_zone=pixel_monitored_zone,
                            parking_statuses=park_map,
                            hud_lines=hud,
                            selected_direction=cfg.counting_direction,
                            in_place=True,
                        )

                        if snapshot_dir and frame_idx in snap_frames:
                            snap_path = (
                                Path(snapshot_dir) / f"session_{session_id}_frame_{frame_idx:04d}.jpg"
                            )
                            snap_path.parent.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(snap_path), annotated)
                            snapshots.append(str(snap_path))

                        if writer is not None:
                            writer.write(annotated)

                        processed = frame_idx

                        if frame_callback is not None:
                            elapsed_now = max(1e-6, time.perf_counter() - t0)
                            total_target = (
                                effective_max_frames
                                if effective_max_frames > 0
                                else meta.total_frames
                            )
                            live_stats = {
                                "session_id": session_id,
                                "frame_index": frame_idx,
                                "total_frames": total_target,
                                "elapsed_sec": round(elapsed_now, 2),
                                "processing_fps": round(frame_idx / elapsed_now, 2),
                                "active_tracks": len(tracks),
                                "unique_vehicles": len(batch_writer.vehicle_cache),
                                "selected_count": line_counter.total_count,
                                "opposite_count": line_counter.opposite_count,
                                "entries": entry_exit_monitor.entry_count,
                                "exits": entry_exit_monitor.exit_count,
                                "inside": entry_exit_monitor.currently_inside_count,
                                "parked": len(parking_detector.currently_parked_tracks()),
                            }
                            frame_callback(frame_idx, annotated, live_stats)

                        if progress_callback is not None:
                            total_target = (
                                effective_max_frames
                                if effective_max_frames > 0
                                else max(meta.total_frames, frame_idx)
                            )
                            progress_callback(frame_idx, total_target)

                    batch_writer.flush()

                # Live stream ended unexpectedly before user stop
                if (
                    source.source_type in {"local_camera", "ip_camera"}
                    and final_status == "completed"
                    and (effective_max_frames <= 0 or processed < effective_max_frames)
                ):
                    final_status = "interrupted"

                self.repository.complete_session(
                    session_id,
                    processed_frames=processed,
                    status=final_status,
                    config_updates={
                        "opposite_direction_count": line_counter.opposite_count,
                        "opposite_by_category": line_counter.opposite_category_counts,
                    },
                )
            except Exception:
                self.repository.fail_session(session_id, processed_frames=processed)
                raise
            except BaseException:
                # Handles Streamlit StopException / KeyboardInterrupt without leaving session 'running'.
                try:
                    self.repository.complete_session(
                        session_id,
                        processed_frames=processed,
                        status="stopped",
                        config_updates={
                            "opposite_direction_count": line_counter.opposite_count,
                            "opposite_by_category": line_counter.opposite_category_counts,
                        },
                    )
                except Exception:
                    pass
                raise
        finally:
            if writer is not None:
                writer.close()
            source.release()

        elapsed = max(1e-6, time.perf_counter() - t0)
        analytics = self.analytics_service.get_session_analytics(session_id)
        return PipelineRunResult(
            session_id=session_id,
            analytics=analytics,
            annotated_video_path=out_vid_str,
            snapshot_paths=snapshots,
            elapsed_sec=round(elapsed, 2),
            processing_fps=round(processed / elapsed, 2),
            status=final_status,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Vehicle Detection, Tracking, and Traffic Analytics Pipeline."
    )
    parser.add_argument("--video", required=True, help="Path to input MP4 or frame directory")
    parser.add_argument("--session-name", default=None, help="Optional session label")
    parser.add_argument(
        "--direction",
        default="both",
        choices=["both", "a_to_b", "b_to_a"],
        help="Counting direction",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = all)")
    parser.add_argument("--output-video", default=None, help="Annotated output MP4 path")
    args = parser.parse_args()

    pipeline = TrafficPipeline()
    cfg = SceneAnalyticsConfig(counting_direction=args.direction)
    res = pipeline.process_video(
        video_path=args.video,
        session_name=args.session_name,
        scene_config=cfg,
        output_video_path=args.output_video,
        max_frames=args.max_frames,
    )
    print(f"Completed session_id={res.session_id} in {res.elapsed_sec}s ({res.processing_fps} FPS)")
    print(f"Annotated video: {res.annotated_video_path}")
    print("Analytics:", res.analytics)


if __name__ == "__main__":
    main()
