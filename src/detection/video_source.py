"""Unified video source abstraction for video files, image sequences, local webcams, and IP cameras."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple
from urllib.parse import urlparse, urlunparse

import cv2
import numpy as np

from src.detection.video_io import VideoMetadata, VideoReader


def sanitize_stream_url(url: str) -> str:
    """Mask embedded username/password credentials in RTSP/HTTP camera URLs."""
    raw = url.strip()
    if "://" not in raw:
        return raw
    parsed = urlparse(raw)
    if parsed.username is None and parsed.password is None:
        return raw
    host = parsed.hostname or ""
    if parsed.port is not None:
        host_port = f"{host}:{parsed.port}"
    else:
        host_port = host
    masked_netloc = f"***:***@{host_port}" if host_port else "***:***"
    return urlunparse(
        (parsed.scheme, masked_netloc, parsed.path, parsed.params, parsed.query, parsed.fragment)
    )


class BaseVideoSource(ABC):
    """Abstract frame source providing consistent frames and metadata to TrafficPipeline."""

    source_type: str  # "file" | "image_sequence" | "local_camera" | "ip_camera"

    @property
    @abstractmethod
    def safe_source_label(self) -> str:
        """Credential-safe source identifier suitable for database and UI display."""

    @property
    @abstractmethod
    def metadata(self) -> VideoMetadata:
        """Metadata of the opened stream or file."""

    @abstractmethod
    def iter_frames(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Yield (1-based frame_index, elapsed_sec, bgr_frame)."""

    @abstractmethod
    def release(self) -> None:
        """Release underlying capture handles and resources."""

    def __enter__(self) -> "BaseVideoSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class FileVideoSource(BaseVideoSource):
    """Video file or sorted image-sequence directory source backed by VideoReader."""

    def __init__(self, path: str | Path, default_fps: float = 25.0) -> None:
        self._reader = VideoReader(path, default_fps=default_fps)
        self.source_type = (
            "image_sequence" if self._reader.metadata.is_image_sequence else "file"
        )
        self._safe_label = str(Path(path))

    @property
    def safe_source_label(self) -> str:
        return self._safe_label

    @property
    def metadata(self) -> VideoMetadata:
        return self._reader.metadata

    def iter_frames(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        yield from self._reader

    def release(self) -> None:
        self._reader.close()


class _OpenCVStreamSource(BaseVideoSource):
    """Shared live-capture implementation for LocalCameraSource and IPCameraSource."""

    def __init__(
        self,
        capture_target: int | str,
        source_type: str,
        safe_label: str,
        default_fps: float = 25.0,
        reconnect_attempts: int = 3,
        reconnect_delay_sec: float = 0.5,
        requested_width: Optional[int] = None,
        requested_height: Optional[int] = None,
    ) -> None:
        self._capture_target = capture_target
        self.source_type = source_type
        self._safe_label = safe_label
        self.default_fps = default_fps
        self.reconnect_attempts = max(0, reconnect_attempts)
        self.reconnect_delay_sec = max(0.0, reconnect_delay_sec)
        self.requested_width = requested_width
        self.requested_height = requested_height

        self._cap = self._open_capture()
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"Unable to open camera source: {self._safe_label}")

        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 120.0:
            fps = default_fps
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Some MJPEG/RTSP streams only populate width/height after reading the first frame
        self._initial_frame: Optional[np.ndarray] = None
        if w <= 0 or h <= 0:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._cap.release()
                raise RuntimeError(f"Camera opened but failed to read initial frame: {self._safe_label}")
            h, w = frame.shape[:2]
            self._initial_frame = frame

        self._metadata = VideoMetadata(
            source_path=self._safe_label,
            width=w,
            height=h,
            fps=fps,
            total_frames=0,
            is_image_sequence=False,
        )

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self._capture_target)
        if self.requested_width and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
        if self.requested_height and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
        return cap

    @property
    def safe_source_label(self) -> str:
        return self._safe_label

    @property
    def metadata(self) -> VideoMetadata:
        return self._metadata

    def read_single_frame(self) -> Optional[np.ndarray]:
        """Read one frame (used for preview/connection testing), reconnecting if needed."""
        if self._initial_frame is not None:
            frame = self._initial_frame
            self._initial_frame = None
            return frame
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if ok and frame is not None:
            return frame
        return self._attempt_reconnect_and_read()

    def _attempt_reconnect_and_read(self) -> Optional[np.ndarray]:
        for _ in range(self.reconnect_attempts):
            if self._cap is not None:
                self._cap.release()
            if self.reconnect_delay_sec > 0:
                time.sleep(self.reconnect_delay_sec)
            self._cap = self._open_capture()
            if self._cap.isOpened():
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    return frame
        return None

    def iter_frames(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Continuously yield (1-based frame_index, elapsed_sec, frame) until stream ends or fails."""
        t0 = time.monotonic()
        idx = 0
        while True:
            frame = self.read_single_frame()
            if frame is None:
                break
            idx += 1
            yield idx, time.monotonic() - t0, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._initial_frame = None


class LocalCameraSource(_OpenCVStreamSource):
    """Live local webcam source via OpenCV VideoCapture(camera_index)."""

    def __init__(
        self,
        camera_index: int = 0,
        default_fps: float = 25.0,
        reconnect_attempts: int = 2,
        reconnect_delay_sec: float = 0.25,
        requested_width: Optional[int] = None,
        requested_height: Optional[int] = None,
    ) -> None:
        if camera_index < 0:
            raise ValueError("camera_index must be >= 0")
        super().__init__(
            capture_target=camera_index,
            source_type="local_camera",
            safe_label=f"local_camera:{camera_index}",
            default_fps=default_fps,
            reconnect_attempts=reconnect_attempts,
            reconnect_delay_sec=reconnect_delay_sec,
            requested_width=requested_width,
            requested_height=requested_height,
        )


class IPCameraSource(_OpenCVStreamSource):
    """Live IP camera / phone webcam stream source (HTTP, MJPEG, RTSP) with masked credentials."""

    ALLOWED_SCHEMES = {"http", "https", "rtsp", "rtsps"}

    def __init__(
        self,
        stream_url: str,
        default_fps: float = 25.0,
        reconnect_attempts: int = 3,
        reconnect_delay_sec: float = 0.5,
    ) -> None:
        cleaned = stream_url.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in self.ALLOWED_SCHEMES or not parsed.netloc:
            raise ValueError(
                "Invalid IP camera URL. Supported schemes: http://, https://, rtsp://, rtsps://"
            )
        super().__init__(
            capture_target=cleaned,
            source_type="ip_camera",
            safe_label=sanitize_stream_url(cleaned),
            default_fps=default_fps,
            reconnect_attempts=reconnect_attempts,
            reconnect_delay_sec=reconnect_delay_sec,
        )


class BufferFrameSource(BaseVideoSource):
    """In-memory frame source for browser camera captures (`st.camera_input`)."""

    def __init__(
        self,
        frames: Sequence[np.ndarray],
        safe_label: str = "browser_camera:0",
        source_type: str = "browser_camera",
        default_fps: float = 15.0,
    ) -> None:
        valid_frames = [np.ascontiguousarray(f) for f in frames if f is not None and f.size > 0]
        if not valid_frames:
            raise ValueError("Browser camera capture contains no readable image frame.")
        self._frames = valid_frames
        self.source_type = source_type
        self._safe_label = safe_label
        h, w = valid_frames[0].shape[:2]
        self._fps = float(default_fps) if default_fps > 0 else 15.0
        self._metadata = VideoMetadata(
            source_path=safe_label,
            width=w,
            height=h,
            fps=self._fps,
            total_frames=len(valid_frames),
            is_image_sequence=False,
        )

    @property
    def safe_source_label(self) -> str:
        return self._safe_label

    @property
    def metadata(self) -> VideoMetadata:
        return self._metadata

    def iter_frames(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        for idx, frame in enumerate(self._frames, start=1):
            yield idx, (idx - 1) / self._fps, frame

    def release(self) -> None:
        self._frames = []


def extract_first_valid_frame(
    source_path: str | Path, default_fps: float = 25.0
) -> Tuple[VideoMetadata, np.ndarray]:
    """Read only the first valid frame and metadata without processing the full video."""
    with FileVideoSource(source_path, default_fps=default_fps) as src:
        meta = src.metadata
        for _, _, frame in src.iter_frames():
            return meta, frame.copy()
    raise RuntimeError(f"Video source contains no readable frames: {source_path}")


def probe_live_camera_connection(
    mode: str,
    camera_index: int = 0,
    stream_url: str = "",
    default_fps: float = 25.0,
) -> Tuple[bool, str, Optional[np.ndarray], Optional[VideoMetadata]]:
    """Test local webcam or IP stream connectivity and return one preview frame safely."""
    src: Optional[_OpenCVStreamSource] = None
    try:
        if mode == "local_camera":
            src = LocalCameraSource(
                camera_index=camera_index,
                default_fps=default_fps,
                reconnect_attempts=0,
            )
        elif mode == "ip_camera":
            src = IPCameraSource(
                stream_url=stream_url,
                default_fps=default_fps,
                reconnect_attempts=0,
            )
        else:
            return False, f"Unsupported live camera mode: {mode}", None, None

        frame = src.read_single_frame()
        if frame is None:
            return (
                False,
                f"Connected to {src.safe_source_label}, but no video frame was received.",
                None,
                src.metadata,
            )
        return (
            True,
            f"Connected to {src.safe_source_label} ({src.metadata.width}x{src.metadata.height} @ {src.metadata.fps:.1f} FPS).",
            frame.copy(),
            src.metadata,
        )
    except Exception as exc:
        safe_err = sanitize_stream_url(str(exc))
        if mode == "local_camera" and "Unable to open camera source" in safe_err:
            safe_err = (
                f"{safe_err} — No host webcam accessible here "
                "(normal on Streamlit Cloud). Switch to 📸 Browser Camera or 🌐 IP Webcam."
            )
        return False, safe_err, None, None
    finally:
        if src is not None:
            src.release()
