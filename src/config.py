"""Application configuration management using environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Central configuration loaded from environment variables with safe defaults."""

    # Database
    database_url: str = os.getenv(
        "DATABASE_URL", "sqlite:///data/traffic_analytics.db"
    )

    # Detection
    detector_model_path: str = os.getenv("DETECTOR_MODEL_PATH", "models/yolo11n.pt")
    detector_device: str = os.getenv("DETECTOR_DEVICE", "auto")
    detector_confidence: float = float(os.getenv("DETECTOR_CONFIDENCE", "0.30"))
    detector_iou: float = float(os.getenv("DETECTOR_IOU", "0.45"))
    class_mapping_mode: str = os.getenv("CLASS_MAPPING_MODE", "coco")

    # ByteTrack tracking
    track_high_thresh: float = float(os.getenv("TRACK_HIGH_THRESH", "0.45"))
    track_low_thresh: float = float(os.getenv("TRACK_LOW_THRESH", "0.10"))
    track_match_thresh: float = float(os.getenv("TRACK_MATCH_THRESH", "0.70"))
    track_buffer_frames: int = int(os.getenv("TRACK_BUFFER_FRAMES", "30"))

    # Video processing & parking thresholds
    video_default_fps: float = float(os.getenv("VIDEO_DEFAULT_FPS", "25.0"))
    video_max_frames: int = int(os.getenv("VIDEO_MAX_FRAMES", "0"))
    parking_stationary_radius_px: float = float(
        os.getenv("PARKING_STATIONARY_RADIUS_PX", "12.0")
    )
    parking_temp_stop_sec: float = float(os.getenv("PARKING_TEMP_STOP_SEC", "1.5"))
    parking_threshold_sec: float = float(os.getenv("PARKING_THRESHOLD_SEC", "4.0"))

    # LLM Chatbot
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    chatbot_allow_sql_fallback: bool = (
        os.getenv("CHATBOT_ALLOW_SQL_FALLBACK", "true").lower() == "true"
    )
    chatbot_max_sql_rows: int = int(os.getenv("CHATBOT_MAX_SQL_ROWS", "100"))


@dataclass
class SceneAnalyticsConfig:
    """Per-video spatial configuration for counting lines, parking ROIs, and entry/exit zones.

    Coordinates are normalized [0.0, 1.0] relative to frame width/height so defaults
    scale cleanly across 960x540 UA-DETRAC videos and 768x432 or 1080p streams.
    """

    counting_line_name: str = "main_road_line"
    counting_line_start: Tuple[float, float] = (0.05, 0.58)
    counting_line_end: Tuple[float, float] = (0.95, 0.58)
    counting_direction: str = "both"  # "a_to_b" | "b_to_a" | "both"
    detector_confidence: Optional[float] = None

    parking_zones: List[Tuple[str, List[Tuple[float, float]]]] = field(
        default_factory=lambda: [
            (
                "curbside_parking_zone",
                [(0.02, 0.55), (0.32, 0.55), (0.32, 0.95), (0.02, 0.95)],
            )
        ]
    )
    parking_stationary_radius_px: float = float(
        os.getenv("PARKING_STATIONARY_RADIUS_PX", "12.0")
    )
    parking_temp_stop_sec: float = float(os.getenv("PARKING_TEMP_STOP_SEC", "1.5"))
    parking_threshold_sec: float = float(os.getenv("PARKING_THRESHOLD_SEC", "4.0"))

    monitored_zone_name: str = "main_intersection_zone"
    monitored_zone_polygon: List[Tuple[float, float]] = field(
        default_factory=lambda: [(0.08, 0.22), (0.92, 0.22), (0.92, 0.92), (0.08, 0.92)]
    )
    entry_exit_debounce_frames: int = 2

    def to_pixel_line(self, width: int, height: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Convert normalized counting line endpoints to integer pixel coordinates."""
        return (
            (int(self.counting_line_start[0] * width), int(self.counting_line_start[1] * height)),
            (int(self.counting_line_end[0] * width), int(self.counting_line_end[1] * height)),
        )

    def to_pixel_parking_zones(self, width: int, height: int) -> List[Tuple[str, List[Tuple[int, int]]]]:
        """Convert normalized parking zone polygons to pixel coordinates."""
        return [
            (name, [(int(x * width), int(y * height)) for x, y in poly])
            for name, poly in self.parking_zones
        ]

    def to_pixel_monitored_zone(self, width: int, height: int) -> List[Tuple[int, int]]:
        """Convert normalized monitored zone polygon to pixel coordinates."""
        return [(int(x * width), int(y * height)) for x, y in self.monitored_zone_polygon]


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()


def ensure_project_dirs() -> None:
    """Ensure standard runtime directories exist."""
    for folder in ("data", "models", "outputs"):
        Path(folder).mkdir(parents=True, exist_ok=True)
