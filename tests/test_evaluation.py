"""Tests for UA-DETRAC XML/CSV parsing and separated detection/tracking evaluators."""

from pathlib import Path

from src.evaluation.ua_detrac_eval import (
    GroundTruthObject,
    SequenceGroundTruth,
    evaluate_raw_detections,
    evaluate_tracking,
    load_ua_detrac_csv,
    load_ua_detrac_xml,
)
from src.schemas import BBox


def _gt_single_frame(boxes, frame_idx=1):
    return SequenceGroundTruth(
        sequence_name="synthetic",
        frames={
            frame_idx: [
                GroundTruthObject(frame_idx, i + 1, "car", b)
                for i, b in enumerate(boxes)
            ]
        },
        ignored_regions={},
    )


def test_raw_detection_one_to_one_matching():
    gt = _gt_single_frame([BBox(0, 0, 100, 100)])
    metrics = evaluate_raw_detections(gt, {1: [BBox(0, 0, 100, 100)]}, iou_threshold=0.50)
    assert metrics["tp"] == 1.0
    assert metrics["fp"] == 0.0
    assert metrics["fn"] == 0.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["mean_iou"] == 1.0


def test_raw_detection_duplicate_predictions_for_one_gt():
    gt = _gt_single_frame([BBox(0, 0, 100, 100)])
    # Two overlapping predictions for a single GT box -> 1 TP, 1 FP
    metrics = evaluate_raw_detections(
        gt,
        {1: [BBox(0, 0, 100, 100), BBox(5, 5, 95, 95)]},
        iou_threshold=0.50,
    )
    assert metrics["tp"] == 1.0
    assert metrics["fp"] == 1.0
    assert metrics["fn"] == 0.0
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0


def test_raw_detection_unmatched_predictions_and_unmatched_gt():
    gt = _gt_single_frame([BBox(0, 0, 100, 100), BBox(200, 200, 300, 300)])
    # One matches first GT, one is far away FP, second GT is missed FN
    metrics = evaluate_raw_detections(
        gt,
        {1: [BBox(0, 0, 100, 100), BBox(500, 500, 600, 600)]},
        iou_threshold=0.50,
    )
    assert metrics["tp"] == 1.0
    assert metrics["fp"] == 1.0
    assert metrics["fn"] == 1.0
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1_score"] == 0.5


def test_raw_detection_iou_below_and_exactly_at_threshold():
    gt = _gt_single_frame([BBox(0, 0, 100, 100)])
    # IoU = 40*100 / (100*100 + 100*100 - 4000) = 4000/16000 = 0.25 (< 0.50)
    below = evaluate_raw_detections(gt, {1: [BBox(60, 0, 160, 100)]}, iou_threshold=0.50)
    assert below["tp"] == 0.0
    assert below["fp"] == 1.0
    assert below["fn"] == 1.0
    assert below["mean_iou"] == 0.0

    # Exact IoU = 0.50: GT=[0,0,100,100] (area 10000), Pred=[0,0,50,100] (area 5000) -> 5000/10000 = 0.50
    exact = evaluate_raw_detections(gt, {1: [BBox(0, 0, 50, 100)]}, iou_threshold=0.50)
    assert exact["tp"] == 1.0
    assert exact["fp"] == 0.0
    assert exact["fn"] == 0.0
    assert exact["mean_iou"] == 0.5


def test_raw_detection_empty_predictions_and_empty_gt():
    gt = _gt_single_frame([BBox(0, 0, 50, 50), BBox(100, 100, 150, 150)])
    empty_preds = evaluate_raw_detections(gt, {1: []}, iou_threshold=0.50)
    assert empty_preds["tp"] == 0.0
    assert empty_preds["fn"] == 2.0
    assert empty_preds["precision"] == 0.0
    assert empty_preds["recall"] == 0.0
    assert empty_preds["f1_score"] == 0.0

    empty_gt = SequenceGroundTruth("empty", frames={}, ignored_regions={})
    only_preds = evaluate_raw_detections(empty_gt, {1: [BBox(0, 0, 50, 50)]}, iou_threshold=0.50)
    assert only_preds["tp"] == 0.0
    assert only_preds["fp"] == 1.0
    assert only_preds["precision"] == 0.0
    assert only_preds["recall"] == 0.0


def test_raw_detection_multiple_vehicles_same_frame():
    gt = _gt_single_frame([BBox(0, 0, 60, 60), BBox(100, 100, 160, 160), BBox(220, 220, 280, 280)])
    preds = {1: [BBox(220, 220, 280, 280), BBox(2, 2, 58, 58), BBox(100, 100, 155, 155)]}
    metrics = evaluate_raw_detections(gt, preds, iou_threshold=0.50)
    assert metrics["tp"] == 3.0
    assert metrics["fp"] == 0.0
    assert metrics["fn"] == 0.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["mean_iou"] > 0.85


def test_load_ua_detrac_xml_and_perfect_tracking_eval(tmp_path):
    xml_file = tmp_path / "MVI_test.xml"
    xml_file.write_text(
        """<sequence name="MVI_test">
  <ignored_region>
    <box left="0" top="0" width="50" height="50"/>
  </ignored_region>
  <frame num="1">
    <target_list>
      <target id="1">
        <box left="100" top="100" width="80" height="40"/>
        <attribute occlusion="0" truncation_ratio="0" vehicle_type="car"/>
      </target>
    </target_list>
  </frame>
  <frame num="2">
    <target_list>
      <target id="1">
        <box left="108" top="100" width="80" height="40"/>
        <attribute occlusion="0" truncation_ratio="0" vehicle_type="car"/>
      </target>
    </target_list>
  </frame>
</sequence>
""",
        encoding="utf-8",
    )

    gt = load_ua_detrac_xml(xml_file)
    assert gt.sequence_name == "MVI_test"
    assert gt.frames[1][0].category == "car"

    preds = {
        1: [(10, BBox(100, 100, 180, 140)), (99, BBox(10, 10, 40, 40))],
        2: [(10, BBox(108, 100, 188, 140))],
    }
    metrics = evaluate_tracking(gt, preds, iou_threshold=0.5)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["mota"] == 1.0
    assert metrics["idf1"] == 1.0
    assert metrics["id_switches"] == 0.0


def test_load_real_ua_detrac_csv_sample():
    csv_path = Path("data/sample_ua_detrac/detrac_1_MVI_20011/annotations.csv")
    if not csv_path.exists():
        return
    gt = load_ua_detrac_csv(csv_path, max_frames=10)
    assert len(gt.frames) == 10
    assert len(gt.ignored_regions.get(1, [])) > 0
