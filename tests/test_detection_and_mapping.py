"""Tests for vehicle class mapping and real YOLO11n detection inference."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detection.class_mapping import VehicleClassMapper
from src.detection.detector import VehicleDetector
from src.detection.visualizer import draw_detections
from src.schemas import BBox, Detection


def test_coco_class_mapping_does_not_fabricate_van():
    mapper = VehicleClassMapper(mode="coco")
    assert mapper.map_detection(2, "car") == "car"
    assert mapper.map_detection(5, "bus") == "bus"
    assert mapper.map_detection(7, "truck") == "truck"
    assert mapper.map_detection(3, "motorcycle") == "motorcycle"
    assert mapper.map_detection(1, "bicycle") == "bicycle"
    # Person (0) and traffic light (9) are excluded
    assert mapper.map_detection(0, "person") is None
    assert mapper.map_detection(9, "traffic light") is None
    assert mapper.supports_van() is False


def test_detrac_class_mapping_supports_van():
    mapper = VehicleClassMapper(
        mode="detrac", model_names={0: "car", 1: "bus", 2: "van", 3: "others"}
    )
    assert mapper.map_detection(0) == "car"
    assert mapper.map_detection(1) == "bus"
    assert mapper.map_detection(2) == "van"
    assert mapper.map_detection(3) == "others"
    assert mapper.supports_van() is True


def test_draw_detections_preserves_shape():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = [
        Detection(
            frame_index=1,
            bbox=BBox(20, 30, 120, 110),
            category="car",
            confidence=0.88,
            raw_class_id=2,
            raw_class_name="car",
        )
    ]
    vis = draw_detections(frame, dets)
    assert vis.shape == frame.shape
    assert not np.array_equal(vis, frame)


def test_real_yolo11n_detection_on_ua_detrac_frame():
    sample_img = Path("data/sample_ua_detrac/detrac_1_MVI_20011/image000001.jpg")
    if not sample_img.exists():
        pytest.skip("Sample UA-DETRAC image not present")

    detector = VehicleDetector(
        model_path="models/yolo11n.pt",
        confidence_threshold=0.25,
        device="cpu",
        class_mapping_mode="coco",
    )
    frame = cv2.imread(str(sample_img))
    assert frame is not None
    dets = detector.detect_frame(frame, frame_index=1)
    assert len(dets) > 0
    for d in dets:
        assert d.category in {"car", "bus", "truck", "motorcycle", "bicycle"}
        assert 0.25 <= d.confidence <= 1.0
        assert d.bbox.width > 0 and d.bbox.height > 0
