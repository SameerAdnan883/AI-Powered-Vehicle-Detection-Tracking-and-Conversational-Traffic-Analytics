"""End-to-end vehicle detection, tracking, analytics, and DB persistence pipeline."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

    def start_live_session(
        self,
        session_name: str,
        source_label: str,
        width: int,
        height: int,
        fps: float = 15.0,
        scene_config: Optional[SceneAnalyticsConfig] = None,
        max_frames: int = 0,
        save_annotated_video: bool = True,
        snapshot_dir: Optional[str | Path] = "outputs",
    ) -> "LiveCameraSessionProcessor":
        """Create an incremental LiveCameraSessionProcessor for client-streamed frames."""
        return LiveCameraSessionProcessor(
            pipeline=self,
            session_name=session_name,
            source_label=source_label,
            width=width,
            height=height,
            fps=fps,
            scene_config=scene_config,
            max_frames=max_frames,
            save_annotated_video=save_annotated_video,
            snapshot_dir=snapshot_dir,
        )


class LiveCameraSessionProcessor:
    """Incremental single-frame processor for continuous WebRTC/browser-streamed device cameras.

    Reuses the exact same cached VehicleDetector, ByteTracker, VirtualLineCounter,
    ParkingDetector, EntryExitMonitor, and TrafficRepository logic as file/RTSP streams,
    while persisting each frame safely via thread-safe short SQLite WAL transactions.
    """

    def __init__(
        self,
        pipeline: "TrafficPipeline",
        session_name: str,
        source_label: str,
        width: int,
        height: int,
        fps: float,
        scene_config: Optional[SceneAnalyticsConfig] = None,
        max_frames: int = 0,
        save_annotated_video: bool = True,
        snapshot_dir: Optional[str | Path] = "outputs",
    ) -> None:
        self.pipeline = pipeline
        self.cfg = scene_config or SceneAnalyticsConfig()
        self.max_frames = max(0, int(max_frames))
        self.snapshot_dir = snapshot_dir

        eff_conf = (
            self.cfg.detector_confidence
            if self.cfg.detector_confidence is not None
            else pipeline.settings.detector_confidence
        )
        self.detector = pipeline.get_or_create_detector(
            confidence_threshold=eff_conf, warmup=True
        )
        self.tracker = ByteTracker(
            high_thresh=pipeline.settings.track_high_thresh,
            low_thresh=pipeline.settings.track_low_thresh,
            match_thresh=pipeline.settings.track_match_thresh,
            track_buffer_frames=pipeline.settings.track_buffer_frames,
        )

        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps > 0 else 15.0
        self.pixel_line = self.cfg.to_pixel_line(self.width, self.height)
        self.pixel_parking_zones = self.cfg.to_pixel_parking_zones(self.width, self.height)
        self.pixel_monitored_zone = self.cfg.to_pixel_monitored_zone(self.width, self.height)

        self.line_counter = VirtualLineCounter(
            line_name=self.cfg.counting_line_name,
            line_start=self.pixel_line[0],
            line_end=self.pixel_line[1],
            selected_direction=self.cfg.counting_direction,
        )
        self.parking_detector = ParkingDetector(
            parking_zones=self.pixel_parking_zones,
            stationary_radius_px=self.cfg.parking_stationary_radius_px,
            temp_stop_sec=self.cfg.parking_temp_stop_sec,
            parking_threshold_sec=self.cfg.parking_threshold_sec,
        )
        self.entry_exit_monitor = EntryExitMonitor(
            zone_name=self.cfg.monitored_zone_name,
            polygon=self.pixel_monitored_zone,
            debounce_frames=self.cfg.entry_exit_debounce_frames,
        )

        initial_cfg = {
            "source_type": "local_camera",
            "source_identifier": source_label,
            "class_mapping_mode": pipeline.settings.class_mapping_mode,
            "detector_confidence": eff_conf,
            "counting_line": [self.pixel_line[0], self.pixel_line[1]],
            "counting_line_norm": [self.cfg.counting_line_start, self.cfg.counting_line_end],
            "selected_direction": self.cfg.counting_direction,
            "parking_threshold_sec": self.cfg.parking_threshold_sec,
            "parking_zones_norm": [
                {"name": z_name, "poly": [[round(float(x), 4), round(float(y), 4)] for x, y in poly]}
                for z_name, poly in self.cfg.parking_zones
            ],
            "parking_zones_count": len(self.cfg.parking_zones),
            "opposite_direction_count": 0,
            "opposite_by_category": {},
        }
        db_session = pipeline.repository.create_session(
            session_name=session_name,
            video_path=source_label,
            width=self.width,
            height=self.height,
            fps=self.fps,
            total_frames=0,
            detector_model=pipeline.settings.detector_model_path,
            config=initial_cfg,
        )
        self.session_id = db_session.id

        self.output_video_path: Optional[str] = None
        self.writer: Optional[VideoWriter] = None
        if save_annotated_video:
            self.output_video_path = f"outputs/session_{self.session_id}_{session_name}_annotated.mp4"
            self.writer = VideoWriter(
                self.output_video_path,
                self.fps,
                self.width,
                self.height,
                async_write=True,
            )

        self.vehicle_cache: Dict[int, int] = {}
        self.counted_pairs_cache: set = set()
        self.parked_pairs_cache: set = set()
        self.snapshots: List[str] = []
        self.processed = 0
        self.t0 = time.perf_counter()
        self.finished = False

    def process_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run one detection/tracking/analytics/DB step on an incoming live frame."""
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)

        self.processed += 1
        frame_idx = self.processed
        ts_sec = max(0.0, time.perf_counter() - self.t0)

        detections = self.detector.detect_frame(frame_bgr, frame_index=frame_idx)
        tracks = self.tracker.update(detections, frame_index=frame_idx, timestamp_sec=ts_sec)
        counting_evts = self.line_counter.update(tracks)
        parking_upds = self.parking_detector.update(tracks, frame_index=frame_idx, timestamp_sec=ts_sec)
        ee_evts = self.entry_exit_monitor.update(tracks)

        with self.pipeline.repository.db_manager.session_scope() as db:
            self.pipeline.repository._persist_frame_into_session(
                db=db,
                session_id=self.session_id,
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                detections=detections,
                tracks=tracks,
                counting_events=counting_evts,
                parking_updates=parking_upds,
                entry_exit_events=ee_evts,
                vehicle_cache=self.vehicle_cache,
                persist_all_detections=True,
                orm_vehicle_cache=None,
                counted_pairs_cache=self.counted_pairs_cache,
                parked_pairs_cache=self.parked_pairs_cache,
            )

        status_rank = {"potentially_parked": 3, "temporarily_stopped": 2, "moving": 1, "exited_region": 0}
        park_map: Dict[int, Any] = {}
        for u in parking_upds:
            prev_u = park_map.get(u.track_id)
            if prev_u is None or status_rank.get(u.status, 0) > status_rank.get(prev_u.status, 0):
                park_map[u.track_id] = u

        hud = [
            f"Session #{self.session_id} | Frame {frame_idx} ({ts_sec:.1f}s)",
            f"Active Tracks: {len(tracks)} | Passed ({self.cfg.counting_direction}): {self.line_counter.total_count}",
            f"In Zone: {self.entry_exit_monitor.currently_inside_count} (In:{self.entry_exit_monitor.entry_count} Out:{self.entry_exit_monitor.exit_count})",
            f"Parked: {len(self.parking_detector.currently_parked_tracks())} | Opposite Ignored: {self.line_counter.opposite_count}",
        ]
        annotated = draw_tracked_scene(
            frame=frame_bgr,
            tracks=tracks,
            counting_line=self.pixel_line,
            parking_zones=self.pixel_parking_zones,
            monitored_zone=self.pixel_monitored_zone,
            parking_statuses=park_map,
            hud_lines=hud,
            selected_direction=self.cfg.counting_direction,
            in_place=True,
        )

        if self.snapshot_dir and frame_idx in {15, 75, 150}:
            snap_path = Path(self.snapshot_dir) / f"session_{self.session_id}_frame_{frame_idx:04d}.jpg"
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(snap_path), annotated)
            self.snapshots.append(str(snap_path))

        if self.writer is not None:
            self.writer.write(annotated)

        elapsed_now = max(1e-6, time.perf_counter() - self.t0)
        stats = {
            "session_id": self.session_id,
            "frame_index": frame_idx,
            "total_frames": self.max_frames,
            "elapsed_sec": round(elapsed_now, 2),
            "processing_fps": round(frame_idx / elapsed_now, 2),
            "active_tracks": len(tracks),
            "unique_vehicles": len(self.vehicle_cache),
            "selected_count": self.line_counter.total_count,
            "opposite_count": self.line_counter.opposite_count,
            "entries": self.entry_exit_monitor.entry_count,
            "exits": self.entry_exit_monitor.exit_count,
            "inside": self.entry_exit_monitor.currently_inside_count,
            "parked": len(self.parking_detector.currently_parked_tracks()),
        }
        return annotated, stats

    def finish(self, status: str = "stopped") -> PipelineRunResult:
        """Finalize writer, SQLite session status, and compute session summary."""
        if not self.finished:
            self.finished = True
            if self.writer is not None:
                self.writer.close()
                self.writer = None
            self.pipeline.repository.complete_session(
                self.session_id,
                processed_frames=self.processed,
                status=status,
                config_updates={
                    "opposite_direction_count": self.line_counter.opposite_count,
                    "opposite_by_category": self.line_counter.opposite_category_counts,
                },
            )
        elapsed = max(1e-6, time.perf_counter() - self.t0)
        analytics = self.pipeline.analytics_service.get_session_analytics(self.session_id)
        return PipelineRunResult(
            session_id=self.session_id,
            analytics=analytics,
            annotated_video_path=self.output_video_path,
            snapshot_paths=self.snapshots,
            elapsed_sec=round(elapsed, 2),
            processing_fps=round(self.processed / elapsed, 2),
            status=status,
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
