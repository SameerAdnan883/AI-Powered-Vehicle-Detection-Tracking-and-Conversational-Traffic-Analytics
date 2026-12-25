"""Video and image-sequence I/O utilities built on OpenCV."""

from __future__ import annotations

import logging
import os
import queue
import re
import secrets
import shutil
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

_logger = logging.getLogger(__name__)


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


_MOOV_CONTAINER_BOXES = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta"}


def _patch_moov_chunk_offsets(buf: bytearray, start: int, end: int, delta: int) -> None:
    """Recursively shift stco/co64 chunk offsets inside a moov box buffer."""
    pos = start
    while pos + 8 <= end:
        box_size, box_type = struct.unpack_from(">I4s", buf, pos)
        hdr = 8
        if box_size == 1 and pos + 16 <= end:
            box_size = struct.unpack_from(">Q", buf, pos + 8)[0]
            hdr = 16
        elif box_size == 0:
            box_size = end - pos
        if box_size < hdr or pos + box_size > end:
            break

        if box_type == b"stco" and box_size >= hdr + 8:
            count = struct.unpack_from(">I", buf, pos + hdr + 4)[0]
            entries_start = pos + hdr + 8
            for i in range(count):
                off_pos = entries_start + i * 4
                if off_pos + 4 <= pos + box_size:
                    old_off = struct.unpack_from(">I", buf, off_pos)[0]
                    struct.pack_into(">I", buf, off_pos, old_off + delta)
        elif box_type == b"co64" and box_size >= hdr + 8:
            count = struct.unpack_from(">I", buf, pos + hdr + 4)[0]
            entries_start = pos + hdr + 8
            for i in range(count):
                off_pos = entries_start + i * 8
                if off_pos + 8 <= pos + box_size:
                    old_off = struct.unpack_from(">Q", buf, off_pos)[0]
                    struct.pack_into(">Q", buf, off_pos, old_off + delta)
        elif box_type in _MOOV_CONTAINER_BOXES:
            _patch_moov_chunk_offsets(buf, pos + hdr, pos + box_size, delta)

        pos += box_size


def relocate_moov_faststart(src_path: str | Path, dst_path: str | Path) -> Path:
    """Copy MP4 while placing the `moov` atom before `mdat` for instant browser streaming."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    file_size = src.stat().st_size

    atoms: List[Tuple[bytes, int, int]] = []
    with src.open("rb") as f:
        pos = 0
        while pos + 8 <= file_size:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            box_size, box_type = struct.unpack(">I4s", hdr)
            hdr_len = 8
            if box_size == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
                hdr_len = 16
            elif box_size == 0:
                box_size = file_size - pos
            if box_size < hdr_len or pos + box_size > file_size:
                break
            atoms.append((box_type, pos, box_size))
            pos += box_size

    moov_idx = next((i for i, (t, _, _) in enumerate(atoms) if t == b"moov"), None)
    mdat_idx = next((i for i, (t, _, _) in enumerate(atoms) if t == b"mdat"), None)

    if moov_idx is None or mdat_idx is None or moov_idx < mdat_idx:
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst

    # Place moov immediately after ftyp (index 0) and shift chunk offsets by +len(moov)
    insert_idx = 1 if (atoms and atoms[0][0] == b"ftyp") else 0
    _, moov_off, moov_sz = atoms[moov_idx]

    tmp_dst = dst.with_name(f".{dst.stem}_faststart_{os.getpid()}.mp4")
    try:
        with src.open("rb") as fin:
            fin.seek(moov_off)
            moov_buf = bytearray(fin.read(moov_sz))
            _patch_moov_chunk_offsets(moov_buf, 0, len(moov_buf), len(moov_buf))

            with tmp_dst.open("wb") as fout:
                for i in range(insert_idx):
                    _, a_off, a_sz = atoms[i]
                    fin.seek(a_off)
                    fout.write(fin.read(a_sz))
                fout.write(moov_buf)
                for i in range(insert_idx, len(atoms)):
                    if i == moov_idx:
                        continue
                    _, a_off, a_sz = atoms[i]
                    fin.seek(a_off)
                    remaining = a_sz
                    while remaining > 0:
                        chunk = fin.read(min(remaining, 4 * 1024 * 1024))
                        if not chunk:
                            break
                        fout.write(chunk)
                        remaining -= len(chunk)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
    return dst


def _probe_video_fps(video_path: Path, default_fps: float = 30.0) -> float:
    """Read nominal FPS from a video file safely, falling back to default_fps."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if 1.0 <= fps <= 120.0:
                return fps
    except Exception:
        pass
    finally:
        cap.release()
    return default_fps


def prepare_web_playable_mp4(
    src_path: str | Path,
    dst_path: Optional[str | Path] = None,
) -> Path:
    """Ensure MP4 uses browser-compatible H.264 + faststart moov atom for smooth Cloud streaming.

    When `ffmpeg` is available (e.g. Streamlit Community Cloud via `packages.txt`),
    transcodes/normalizes OpenCV output (`mp4v` or high-bitrate `avc1`) to
    cloud-hardened H.264 (`yuv420p`, `-movflags +faststart`, bounded bitrate and
    threads to avoid OOM/CPU stalls) while preserving original resolution and FPS.
    Falls back cleanly to pure-Python `moov` atom relocation (`relocate_moov_faststart`).
    """
    src = Path(src_path)
    target = Path(dst_path) if dst_path is not None else src.with_name(f"{src.stem}_web.mp4")
    target.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        fps = _probe_video_fps(src)
        gop = max(15, min(60, int(round(fps))))
        tmp_out = target.with_name(f".{target.stem}_ffmpeg_{os.getpid()}.mp4")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-threads",
            "2",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "fastdecode",
            "-profile:v",
            "main",
            "-crf",
            "24",
            "-maxrate",
            "3500k",
            "-bufsize",
            "7000k",
            "-g",
            str(gop),
            "-keyint_min",
            str(gop),
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(tmp_out),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
                tmp_out.replace(target)
                return target
            _logger.warning(
                "ffmpeg transcode failed (code=%s) for %s; falling back to faststart relocation: %s",
                proc.returncode,
                src,
                (getattr(proc, "stderr", "") or "").strip()[-300:],
            )
        except Exception as exc:
            _logger.warning(
                "ffmpeg transcode error for %s; falling back to faststart relocation: %s",
                src,
                exc,
            )
        finally:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)

    return relocate_moov_faststart(src, target)


def publish_static_video(
    src_path: str | Path,
    static_dir: str | Path,
    max_keep: int = 3,
    prefix: str = "replay_",
    max_static_bytes: int = 195 * 1024 * 1024,
    min_active_age_sec: float = 1800.0,
    stale_temp_age_sec: float = 900.0,
    active_filenames: Optional[Iterable[str]] = None,
) -> Tuple[Optional[Path], str]:
    """Publish a processed MP4 into Streamlit's static directory for Range-enabled disk streaming.

    Uses an unpredictable token filename (`prefix` + 16-byte URL-safe token), atomic
    temp-file replacement, cleanup of expired stale `.tmp`/`.part` leftovers, and
    active-session-safe retention pruning (`max_keep` newest published files while
    protecting any file pinned in `active_filenames` or newer than `min_active_age_sec`).
    Falls back to returning the durable local file path if the prepared MP4 exceeds
    `max_static_bytes` (Streamlit enforces a 200 MiB static file ceiling).
    """
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(f"Processed video does not exist: {src}")

    static_root = Path(static_dir)
    static_root.mkdir(parents=True, exist_ok=True)
    now = time.time()

    # Clean up only expired leftover temp files so concurrent transcodes are never disrupted.
    for stale_pattern in ("*.tmp", f".{prefix}*.part"):
        for stale in static_root.glob(stale_pattern):
            try:
                if stale_temp_age_sec > 0 and (now - stale.stat().st_mtime) < stale_temp_age_sec:
                    continue
                stale.unlink(missing_ok=True)
            except OSError:
                pass

    token = secrets.token_urlsafe(16)
    target = static_root / f"{prefix}{token}.mp4"
    tmp_target = static_root / f".{prefix}{token}_{os.getpid()}.part"

    try:
        prepare_web_playable_mp4(src, tmp_target)
        if not tmp_target.exists() or tmp_target.stat().st_size == 0:
            return (None, str(src))
        if tmp_target.stat().st_size > max_static_bytes:
            _logger.warning(
                "Prepared MP4 (%d bytes) exceeds static ceiling (%d bytes); falling back to %s",
                tmp_target.stat().st_size,
                max_static_bytes,
                src,
            )
            return (None, str(src))
        tmp_target.replace(target)
    finally:
        if tmp_target.exists():
            tmp_target.unlink(missing_ok=True)

    pinned_names = {str(name) for name in (active_filenames or ())} | {target.name}
    if max_keep >= 1:
        published = sorted(
            static_root.glob(f"{prefix}*.mp4"),
            key=lambda p: (p.stat().st_mtime_ns, p.name),
            reverse=True,
        )
        now_prune = time.time()
        for old_file in published[max_keep:]:
            if old_file.name in pinned_names:
                continue
            try:
                if min_active_age_sec > 0 and (now_prune - old_file.stat().st_mtime) < min_active_age_sec:
                    continue
                old_file.unlink(missing_ok=True)
            except OSError:
                pass

    return (target, f"/app/static/{target.name}")
