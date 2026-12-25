"""Reproducible UA-DETRAC sample extractor and MP4 video assembler.

Uses HTTP Range requests on the public Hugging Face `abhineet123/ua_detrac`
archive so reviewers can download a genuine UA-DETRAC sequence (frames +
`annotations.csv`) and build a 25 FPS `.mp4` video without downloading the full
5.63 GB training archive.
"""

from __future__ import annotations

import argparse
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import cv2

HF_TRAIN_ZIP_URL = (
    "https://huggingface.co/datasets/abhineet123/ua_detrac/"
    "resolve/main/ua_detrac_training_set.zip"
)


class _HttpRangeFile(io.RawIOBase):
    """Seekable read-only file wrapper backed by HTTP Range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.size = int(resp.headers["Content-Length"])
            self.final_url = resp.url
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        req = urllib.request.Request(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def images_to_mp4(image_dir: Path, output_mp4: Path, fps: float = 25.0) -> Path:
    """Assemble sorted JPEG frames into an MP4 video at the given FPS."""
    frames = sorted(image_dir.glob("image*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No image*.jpg frames found in {image_dir}")

    first = cv2.imread(str(frames[0]))
    if first is None:
        raise RuntimeError(f"Failed to read frame: {frames[0]}")
    height, width = first.shape[:2]

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_mp4), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open VideoWriter for {output_mp4}")

    try:
        for frame_path in frames:
            img = cv2.imread(str(frame_path))
            if img is not None:
                writer.write(img)
    finally:
        writer.release()

    return output_mp4


def extract_sequence(
    sequence_prefix: str = "detrac_1_MVI_20011",
    output_root: Path = Path("data/sample_ua_detrac"),
    max_frames: int = 250,
    fps: float = 25.0,
) -> Path:
    """Extract a single UA-DETRAC sequence + annotations and build an MP4."""
    seq_dir = output_root / sequence_prefix
    seq_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(_HttpRangeFile(HF_TRAIN_ZIP_URL)) as zf:
        all_names = zf.namelist()
        ann_name = f"{sequence_prefix}/annotations.csv"
        if ann_name not in all_names:
            raise ValueError(f"Sequence '{sequence_prefix}' not found in archive")

        (seq_dir / "annotations.csv").write_bytes(zf.read(ann_name))

        frame_names = sorted(
            n for n in all_names
            if n.startswith(f"{sequence_prefix}/image") and n.endswith(".jpg")
        )
        if max_frames > 0:
            frame_names = frame_names[:max_frames]

        for idx, member in enumerate(frame_names, start=1):
            target_path = seq_dir / os.path.basename(member)
            if not target_path.exists():
                target_path.write_bytes(zf.read(member))
            if idx % 50 == 0 or idx == len(frame_names):
                print(f"Extracted {idx}/{len(frame_names)} frames...")

    short_name = sequence_prefix.replace("detrac_1_", "")
    if short_name == sequence_prefix and "_" in sequence_prefix:
        parts = sequence_prefix.split("_", 2)
        if len(parts) == 3 and parts[0] == "detrac":
            short_name = parts[2]
    mp4_path = seq_dir / f"{short_name}.mp4"
    images_to_mp4(seq_dir, mp4_path, fps=fps)
    print(f"Built MP4 video: {mp4_path}")
    return mp4_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a real UA-DETRAC sequence sample and build an MP4."
    )
    parser.add_argument("--sequence", default="detrac_1_MVI_20011")
    parser.add_argument("--output-dir", default="data/sample_ua_detrac")
    parser.add_argument("--max-frames", type=int, default=250)
    parser.add_argument("--fps", type=float, default=25.0)
    args = parser.parse_args()

    extract_sequence(
        sequence_prefix=args.sequence,
        output_root=Path(args.output_dir),
        max_frames=args.max_frames,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
