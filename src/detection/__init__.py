"""Vehicle detection package exports."""

from src.detection.class_mapping import (
    COCO_VEHICLE_CLASS_MAP,
    DETRAC_NAME_TO_SYSTEM_MAP,
    VehicleClassMapper,
)
from src.detection.detector import VehicleDetector, resolve_torch_device
from src.detection.video_io import VideoMetadata, VideoReader, VideoWriter
from src.detection.video_source import (
    BaseVideoSource,
    FileVideoSource,
    IPCameraSource,
    LocalCameraSource,
    extract_first_valid_frame,
    probe_live_camera_connection,
    sanitize_stream_url,
)
from src.detection.visualizer import (
    draw_detections,
    draw_scene_preview,
    draw_tracked_scene,
)

__all__ = [
    "COCO_VEHICLE_CLASS_MAP",
    "DETRAC_NAME_TO_SYSTEM_MAP",
    "VehicleClassMapper",
    "VehicleDetector",
    "resolve_torch_device",
    "VideoMetadata",
    "VideoReader",
    "VideoWriter",
    "BaseVideoSource",
    "FileVideoSource",
    "LocalCameraSource",
    "IPCameraSource",
    "extract_first_valid_frame",
    "sanitize_stream_url",
    "probe_live_camera_connection",
    "draw_detections",
    "draw_scene_preview",
    "draw_tracked_scene",
]
