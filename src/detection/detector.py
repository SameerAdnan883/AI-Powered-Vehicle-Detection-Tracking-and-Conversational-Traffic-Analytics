"""YOLO-based vehicle detection module separated from visualization and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from src.detection.class_mapping import COCO_VEHICLE_CLASS_MAP, VehicleClassMapper
from src.schemas import BBox, Detection


def resolve_torch_device(preferred: str = "auto") -> str:
    """Resolve inference device cleanly for Apple Silicon MPS, CUDA, or CPU."""
    pref = preferred.lower().strip()
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _box_center_in_regions(
    bbox: BBox, ignored_regions: Sequence[Tuple[float, float, float, float]]
) -> bool:
    """Return True if a detection's center falls inside any UA-DETRAC ignored region."""
    cx, cy = bbox.center
    for ix1, iy1, ix2, iy2 in ignored_regions:
        if ix1 <= cx <= ix2 and iy1 <= cy <= iy2:
            return True
    return False


class VehicleDetector:
    """Wraps Ultralytics YOLO inference with explicit vehicle class mapping."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n.pt",
        confidence_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        device: str = "auto",
        class_mapping_mode: str = "coco",
        imgsz: int = 640,
    ) -> None:
        self.model_path = str(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = resolve_torch_device(device)
        self.imgsz = imgsz
        self.model = YOLO(self.model_path)
        model_names = {int(k): str(v) for k, v in self.model.names.items()}
        self.class_mapper = VehicleClassMapper(mode=class_mapping_mode, model_names=model_names)
        self._yolo_classes: Optional[List[int]] = (
            sorted(COCO_VEHICLE_CLASS_MAP.keys())
            if self.class_mapper.mode == "coco"
            else None
        )
        self._warmed_up = False

    def warmup(self, frame_shape: Tuple[int, int, int] = (480, 640, 3)) -> None:
        """Warm up model weights and device kernels (e.g., Apple Silicon MPS) once."""
        if self._warmed_up:
            return
        dummy = np.zeros(frame_shape, dtype=np.uint8)
        predict_kwargs = {
            "source": dummy,
            "conf": self.confidence_threshold,
            "iou": self.iou_threshold,
            "imgsz": self.imgsz,
            "device": self.device,
            "verbose": False,
        }
        if self._yolo_classes is not None:
            predict_kwargs["classes"] = self._yolo_classes
        self.model.predict(**predict_kwargs)
        self._warmed_up = True

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        min_confidence: Optional[float] = None,
        ignored_regions: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> List[Detection]:
        """Run inference on a single BGR frame and return mapped vehicle detections."""
        conf = self.confidence_threshold if min_confidence is None else min_confidence
        predict_kwargs = {
            "source": frame_bgr,
            "conf": conf,
            "iou": self.iou_threshold,
            "imgsz": self.imgsz,
            "device": self.device,
            "verbose": False,
        }
        if self._yolo_classes is not None:
            predict_kwargs["classes"] = self._yolo_classes
        results = self.model.predict(**predict_kwargs)
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        xyxy_list = result.boxes.xyxy.cpu().numpy().tolist()
        conf_list = result.boxes.conf.cpu().numpy().tolist()
        cls_list = result.boxes.cls.cpu().numpy().astype(int).tolist()
        self._warmed_up = True

        detections: List[Detection] = []
        for box_coords, score, cls_id in zip(xyxy_list, conf_list, cls_list):
            raw_name = str(self.model.names.get(cls_id, str(cls_id)))
            mapped_cat = self.class_mapper.map_detection(cls_id, raw_name)
            if mapped_cat is None:
                continue

            bbox = BBox(
                x1=float(box_coords[0]),
                y1=float(box_coords[1]),
                x2=float(box_coords[2]),
                y2=float(box_coords[3]),
            )
            if ignored_regions and _box_center_in_regions(bbox, ignored_regions):
                continue

            detections.append(
                Detection(
                    frame_index=frame_index,
                    bbox=bbox,
                    category=mapped_cat,
                    confidence=float(score),
                    raw_class_id=cls_id,
                    raw_class_name=raw_name,
                )
            )
        return detections

    def detect_batch(
        self,
        frames: Iterable[Tuple[int, np.ndarray]],
        min_confidence: Optional[float] = None,
    ) -> List[List[Detection]]:
        """Convenience helper to process multiple (frame_index, frame_bgr) items."""
        return [
            self.detect_frame(frame_bgr=frame, frame_index=idx, min_confidence=min_confidence)
            for idx, frame in frames
        ]
