"""Video and image-sequence I/O utilities built on OpenCV."""

from __future__ import annotations

import queue
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing an input video file or frame directory."""

    source_path: str
    width: int
    height: int
    fps: float
    total_frames: int
    is_image_sequence: bool = False


class VideoReader:
    """Unified frame iterator for MP4/AVI video files and sorted JPEG directories."""

    def __init__(self, source: str | Path, default_fps: float = 25.0) -> None:
        self.source = Path(source)
        self.default_fps = default_fps
        if not self.source.exists():
            raise FileNotFoundError(f"Video source does not exist: {self.source}")

        self.is_image_sequence = self.source.is_dir()
        self._frame_files: List[Path] = []
        self._cap: Optional[cv2.VideoCapture] = None

        if self.is_image_sequence:
            self._frame_files = sorted(
                p
                for p in self.source.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if not self._frame_files:
                raise ValueError(f"No image frames found in directory: {self.source}")
            first = cv2.imread(str(self._frame_files[0]))
            if first is None:
                raise RuntimeError(f"Unable to decode first image: {self._frame_files[0]}")
            h, w = first.shape[:2]
            self.metadata = VideoMetadata(
                source_path=str(self.source),
                width=w,
                height=h,
                fps=default_fps,
                total_frames=len(self._frame_files),
                is_image_sequence=True,
            )
        else:
            cap = cv2.VideoCapture(str(self.source))
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open video file: {self.source}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0:
                fps = default_fps
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._cap = cap
            self.metadata = VideoMetadata(
                source_path=str(self.source),
                width=w,
                height=h,
                fps=fps,
                total_frames=total,
                is_image_sequence=False,
            )

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Yield (1-based frame_index, timestamp_sec, bgr_frame)."""
        fps = self.metadata.fps
        if self.is_image_sequence:
            for idx, frame_path in enumerate(self._frame_files, start=1):
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    continue
                yield idx, (idx - 1) / fps, frame
        else:
            assert self._cap is not None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    break
                idx += 1
                yield idx, (idx - 1) / fps, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class VideoWriter:
    """Thin wrapper around cv2.VideoWriter preferring browser-compatible H.264 (avc1).

    When ``async_write=True``, encoding runs on a dedicated single worker thread
    (owning open, write, and release on the same thread for macOS AVFoundation safety)
    so frame encoding overlaps with GPU/MPS inference.
    """

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        width: int,
        height: int,
        async_write: bool = False,
        queue_size: int = 12,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fps = fps
        self._width = width
        self._height = height
        self._async_write = async_write
        self._writer = None
        self.codec = ""
        self._queue: Optional[queue.Queue] = None
        self._worker: Optional[threading.Thread] = None
        self._worker_error: Optional[BaseException] = None
        self._closed = False

        if not async_write:
            self._writer, self.codec = self._open_cv_writer(self.output_path, fps, width, height)
        else:
            self._queue = queue.Queue(maxsize=max(2, queue_size))
            init_done = threading.Event()
            init_result: Dict[str, Any] = {}

            def _writer_loop() -> None:
                writer_obj = None
                try:
                    writer_obj, codec_name = self._open_cv_writer(
                        self.output_path, self._fps, self._width, self._height
                    )
                    init_result["codec"] = codec_name
                except BaseException as exc:
                    init_result["error"] = exc
                    init_done.set()
                    return

                init_done.set()
                try:
                    while True:
                        item = self._queue.get()
                        try:
                            if item is None:
                                break
                            writer_obj.write(item)
                        finally:
                            self._queue.task_done()
                except BaseException as exc:
                    self._worker_error = exc
                finally:
                    writer_obj.release()

            self._worker = threading.Thread(target=_writer_loop, daemon=True)
            self._worker.start()
            init_done.wait()
            if "error" in init_result:
                self._worker.join(timeout=2.0)
                raise init_result["error"]
            self.codec = str(init_result["codec"])

    @staticmethod
    def _open_cv_writer(
        output_path: Path, fps: float, width: int, height: int
    ) -> Tuple[cv2.VideoWriter, str]:
        for codec in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            if writer.isOpened():
                return writer, codec
            writer.release()
        raise RuntimeError(f"Failed to open VideoWriter at {output_path}")

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            return
        if self._worker_error is not None:
            raise RuntimeError(f"Async VideoWriter error: {self._worker_error}") from self._worker_error
        if self._queue is not None:
            self._queue.put(frame)
        elif self._writer is not None:
            self._writer.write(frame)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._queue is not None and self._worker is not None:
            self._queue.put(None)
            self._worker.join()
            if self._worker_error is not None:
                raise RuntimeError(f"Async VideoWriter error: {self._worker_error}") from self._worker_error
        elif self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
