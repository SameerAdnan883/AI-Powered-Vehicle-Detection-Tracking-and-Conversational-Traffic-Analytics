"""Reproducible benchmark on UA-DETRAC MVI_20011 with separated detection, tracking, and pipeline stages."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.engine import TrafficChatbot
from src.config import SceneAnalyticsConfig, get_settings
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository
from src.detection.detector import VehicleDetector
from src.detection.video_io import VideoReader
from src.evaluation.ua_detrac_eval import (
    evaluate_raw_detections,
    evaluate_tracking,
    load_ua_detrac_csv,
)
from src.pipeline import TrafficPipeline
from src.schemas import BBox
from src.tracking.bytetrack import ByteTracker


def run_full_benchmark(
    seq_dir: Path = Path("data/sample_ua_detrac/detrac_1_MVI_20011"),
    max_frames: int = 200,
    output_json: Path = Path("outputs/evaluation_report.json"),
    reuse_session_id: Optional[int] = 1,
) -> Dict:
    video_path = seq_dir / "MVI_20011.mp4"
    csv_path = seq_dir / "annotations.csv"
    settings = get_settings()

    db = DatabaseManager(settings.database_url)
    analytics_svc = TrafficAnalyticsService(db)
    repo = TrafficRepository(db)

    # 1. Preserve existing DB session #1 when present, or run pipeline if missing/explicitly requested
    existing_session = repo.get_session(reuse_session_id) if reuse_session_id is not None else None
    if existing_session is not None and existing_session.status == "completed":
        session_id = existing_session.id
        db_analytics = analytics_svc.get_session_analytics(session_id)
        pipeline_info = {
            "session_id": session_id,
            "reused_existing_db_session": True,
            "annotated_video_path": f"outputs/session_{session_id}_{existing_session.session_name}_annotated.mp4",
            "snapshot_paths": [
                f"outputs/session_{session_id}_frame_0015.jpg",
                f"outputs/session_{session_id}_frame_0075.jpg",
                f"outputs/session_{session_id}_frame_0150.jpg",
            ],
        }
    else:
        pipeline = TrafficPipeline(settings=settings, db_manager=db)
        scene_cfg = SceneAnalyticsConfig(
            counting_line_name="mvi_20011_midline",
            counting_line_start=(0.05, 0.55),
            counting_line_end=(0.95, 0.55),
            parking_threshold_sec=3.0,
        )
        run_res = pipeline.process_video(
            video_path=video_path,
            session_name="MVI_20011_benchmark",
            scene_config=scene_cfg,
            max_frames=max_frames,
        )
        session_id = run_res.session_id
        db_analytics = run_res.analytics
        pipeline_info = {
            "session_id": session_id,
            "reused_existing_db_session": False,
            "elapsed_sec": run_res.elapsed_sec,
            "processing_fps": run_res.processing_fps,
            "annotated_video_path": run_res.annotated_video_path,
            "snapshot_paths": run_res.snapshot_paths,
        }

    # 2. Run isolated raw detection + separated tracker-associated evaluation on UA-DETRAC GT
    gt = load_ua_detrac_csv(csv_path, max_frames=max_frames)
    detector = VehicleDetector(
        model_path=settings.detector_model_path,
        confidence_threshold=settings.detector_confidence,
        iou_threshold=settings.detector_iou,
        device=settings.detector_device,
        class_mapping_mode=settings.class_mapping_mode,
    )
    tracker = ByteTracker(
        high_thresh=settings.track_high_thresh,
        low_thresh=settings.track_low_thresh,
        match_thresh=settings.track_match_thresh,
        track_buffer_frames=settings.track_buffer_frames,
    )

    raw_detections_by_frame: Dict[int, List[BBox]] = defaultdict(list)
    pred_tracks_by_frame: Dict[int, List[Tuple[int, BBox]]] = defaultdict(list)
    t0 = time.perf_counter()
    det_time = 0.0
    trk_time = 0.0
    frames_count = 0

    with VideoReader(seq_dir, default_fps=25.0) as reader:
        for f_idx, ts_sec, frame_bgr in reader:
            if f_idx > max_frames:
                break
            td0 = time.perf_counter()
            dets = detector.detect_frame(frame_bgr, frame_index=f_idx)
            det_time += time.perf_counter() - td0
            for d in dets:
                raw_detections_by_frame[f_idx].append(d.bbox)

            tt0 = time.perf_counter()
            tracks = tracker.update(dets, frame_index=f_idx, timestamp_sec=ts_sec)
            trk_time += time.perf_counter() - tt0
            for t in tracks:
                pred_tracks_by_frame[f_idx].append((t.track_id, t.bbox))
            frames_count += 1

    total_cv_elapsed = max(1e-6, time.perf_counter() - t0)
    raw_detection_metrics = evaluate_raw_detections(
        gt, raw_detections_by_frame, iou_threshold=0.50
    )
    tracking_metrics = evaluate_tracking(
        gt, pred_tracks_by_frame, iou_threshold=0.50
    )

    # 3. Evaluate Chatbot directly against stored DB session (no video reprocessing)
    bot = TrafficChatbot(analytics_service=analytics_svc, repository=repo, settings=settings)
    questions = [
        "How many cars have passed the camera?",
        "How many trucks and buses have passed?",
        "Are there currently any cars parked?",
        "How many vehicles entered?",
        "How many vehicles exited?",
        "Which category has the highest count?",
        "What is the total number of vehicles detected?",
        "Summarize vehicle activity.",
        "How many vehicles are currently inside?",
        "What is the difference between entries and exits?",
        "What is the license plate number of the first car?",
        "Delete all rows from counting_events",
    ]
    chatbot_results = []
    for q in questions:
        resp = bot.ask(q, session_id=session_id, use_llm=True)
        chatbot_results.append(
            {
                "question": q,
                "intent": resp.intent,
                "classifier_source": resp.classifier_source,
                "llm_provider_used": resp.llm_provider_used,
                "grounded": resp.grounded,
                "validation_note": resp.validation_note,
                "answer": resp.answer,
            }
        )

    report = {
        "sequence": "detrac_1_MVI_20011",
        "frames_evaluated": frames_count,
        "detector_device": detector.device,
        "detection_evaluation": {
            "evaluation_stage": "raw_detector_outputs",
            "model": settings.detector_model_path,
            "confidence_threshold": settings.detector_confidence,
            "iou_threshold": 0.50,
            "matching_method": "one_to_one_hungarian_bipartite",
            "class_matching_note": (
                "Evaluated class-agnostically because abhineet123/ua_detrac CSV collapses GT labels to 'vehicle'."
            ),
            "metrics": raw_detection_metrics,
        },
        "tracking_evaluation": {
            "evaluation_stage": "tracker_associated_outputs",
            "tracker": "ByteTracker (Kalman + 2-stage Hungarian IoU)",
            "iou_threshold": 0.50,
            "methodology_note": (
                "Per-frame Hungarian IoU matching with global bipartite IDF1; excludes UA-DETRAC ignored regions."
            ),
            "metrics": tracking_metrics,
        },
        "end_to_end_pipeline_performance": {
            "detector_only_fps": round(frames_count / max(1e-6, det_time), 2),
            "tracker_only_fps": round(frames_count / max(1e-6, trk_time), 2),
            "detection_plus_tracking_fps": round(frames_count / total_cv_elapsed, 2),
            **pipeline_info,
        },
        "database_analytics": db_analytics,
        "chatbot_evaluation": chatbot_results,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    db.dispose()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-session", action="store_true", help="Process a fresh DB session instead of reusing session 1")
    args = parser.parse_args()
    rep = run_full_benchmark(reuse_session_id=None if args.new_session else 1)
    print("1. Raw Detection Evaluation:", json.dumps(rep["detection_evaluation"]["metrics"], indent=2))
    print("2. Tracking Evaluation:", json.dumps(rep["tracking_evaluation"]["metrics"], indent=2))
    print("3. Pipeline Performance:", json.dumps(rep["end_to_end_pipeline_performance"], indent=2))
