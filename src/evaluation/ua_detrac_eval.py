"""Ground-truth UA-DETRAC loader (CSV & XML) and separated detection/tracking evaluators."""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.schemas import BBox
from src.tracking.bytetrack import compute_iou_matrix


@dataclass(frozen=True)
class GroundTruthObject:
    frame_index: int
    target_id: int
    category: str
    bbox: BBox


@dataclass
class SequenceGroundTruth:
    sequence_name: str
    frames: Dict[int, List[GroundTruthObject]]
    ignored_regions: Dict[int, List[Tuple[float, float, float, float]]]


def load_ua_detrac_csv(csv_path: str | Path, max_frames: int = 0) -> SequenceGroundTruth:
    """Parse HuggingFace abhineet123/ua_detrac annotations.csv into structured GT."""
    path = Path(csv_path)
    frames: Dict[int, List[GroundTruthObject]] = defaultdict(list)
    ignored: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row["filename"]
            digits = "".join(ch for ch in fname if ch.isdigit())
            if not digits:
                continue
            frame_idx = int(digits)
            if max_frames > 0 and frame_idx > max_frames:
                continue

            cls_name = row["class"].strip().lower()
            tid = int(float(row["target_id"]))
            x1 = float(row["xmin"])
            y1 = float(row["ymin"])
            x2 = float(row["xmax"])
            y2 = float(row["ymax"])

            if cls_name == "ignored" or tid < 0:
                ignored[frame_idx].append((x1, y1, x2, y2))
            else:
                frames[frame_idx].append(
                    GroundTruthObject(
                        frame_index=frame_idx,
                        target_id=tid,
                        category=cls_name,
                        bbox=BBox(x1, y1, x2, y2),
                    )
                )

    return SequenceGroundTruth(
        sequence_name=path.parent.name,
        frames=dict(frames),
        ignored_regions=dict(ignored),
    )


def load_ua_detrac_xml(xml_path: str | Path, max_frames: int = 0) -> SequenceGroundTruth:
    """Parse official UA-DETRAC sequence XML (<sequence><frame num=...>) into GT."""
    path = Path(xml_path)
    tree = ET.parse(path)
    root = tree.getroot()
    seq_name = root.attrib.get("name", path.stem)

    global_ignored: List[Tuple[float, float, float, float]] = []
    for ig_box in root.findall("./ignored_region/box"):
        left = float(ig_box.attrib["left"])
        top = float(ig_box.attrib["top"])
        width = float(ig_box.attrib["width"])
        height = float(ig_box.attrib["height"])
        global_ignored.append((left, top, left + width, top + height))

    frames: Dict[int, List[GroundTruthObject]] = defaultdict(list)
    ignored: Dict[int, List[Tuple[float, float, float, float]]] = {}

    for frame_el in root.findall("./frame"):
        frame_idx = int(frame_el.attrib["num"])
        if max_frames > 0 and frame_idx > max_frames:
            continue
        if global_ignored:
            ignored[frame_idx] = list(global_ignored)
        for target_el in frame_el.findall("./target_list/target"):
            tid = int(target_el.attrib["id"])
            box_el = target_el.find("box")
            attr_el = target_el.find("attribute")
            if box_el is None:
                continue
            left = float(box_el.attrib["left"])
            top = float(box_el.attrib["top"])
            width = float(box_el.attrib["width"])
            height = float(box_el.attrib["height"])
            vtype = (
                attr_el.attrib.get("vehicle_type", "car").lower()
                if attr_el is not None
                else "car"
            )
            frames[frame_idx].append(
                GroundTruthObject(
                    frame_index=frame_idx,
                    target_id=tid,
                    category=vtype,
                    bbox=BBox(left, top, left + width, top + height),
                )
            )

    return SequenceGroundTruth(
        sequence_name=seq_name,
        frames=dict(frames),
        ignored_regions=ignored,
    )


def _filter_ignored_predictions(
    items: Sequence[Tuple[int, BBox]],
    ignored_regions: Sequence[Tuple[float, float, float, float]],
) -> Tuple[List[Tuple[int, BBox]], int]:
    """Exclude predictions whose center falls inside UA-DETRAC ignored regions."""
    if not ignored_regions:
        return list(items), 0
    kept: List[Tuple[int, BBox]] = []
    filtered_count = 0
    for pid, pbox in items:
        cx, cy = pbox.center
        in_ignored = any(
            ix1 <= cx <= ix2 and iy1 <= cy <= iy2
            for ix1, iy1, ix2, iy2 in ignored_regions
        )
        if in_ignored:
            filtered_count += 1
        else:
            kept.append((pid, pbox))
    return kept, filtered_count


def _match_frame_one_to_one(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_threshold: float,
) -> List[Tuple[int, int, float]]:
    """Optimal one-to-one bipartite matching via Hungarian algorithm at IoU >= threshold."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)
    row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
    matches: List[Tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        iou = float(iou_mat[r, c])
        if iou >= iou_threshold:
            matches.append((int(r), int(c), iou))
    return matches


def evaluate_raw_detections(
    gt: SequenceGroundTruth,
    pred_detections_by_frame: Dict[int, Sequence[BBox]],
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Evaluate raw detector outputs against ground truth with strict 1-to-1 matching.

    This stage evaluates raw detector bounding boxes BEFORE tracking/Kalman filtering.
    """
    total_gt = 0
    total_pred = 0
    filtered_ignored = 0
    tp = 0
    fp = 0
    fn = 0
    matched_ious: List[float] = []

    all_frame_indices = sorted(set(gt.frames.keys()) | set(pred_detections_by_frame.keys()))

    for f_idx in all_frame_indices:
        gt_objs = gt.frames.get(f_idx, [])
        ig_regs = gt.ignored_regions.get(f_idx, [])
        raw_boxes = [(i, b) for i, b in enumerate(pred_detections_by_frame.get(f_idx, []))]
        kept, n_ign = _filter_ignored_predictions(raw_boxes, ig_regs)
        filtered_ignored += n_ign

        total_gt += len(gt_objs)
        total_pred += len(kept)

        if not gt_objs:
            fp += len(kept)
            continue
        if not kept:
            fn += len(gt_objs)
            continue

        gt_arr = np.array([g.bbox.as_xyxy() for g in gt_objs], dtype=np.float64)
        pred_arr = np.array([b.as_xyxy() for _, b in kept], dtype=np.float64)
        matches = _match_frame_one_to_one(gt_arr, pred_arr, iou_threshold=iou_threshold)

        tp += len(matches)
        matched_ious.extend(iou for _, _, iou in matches)
        fn += len(gt_objs) - len(matches)
        fp += len(kept) - len(matches)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "frames_evaluated": float(len(all_frame_indices)),
        "iou_threshold": float(iou_threshold),
        "total_gt_objects": float(total_gt),
        "total_predictions": float(total_pred),
        "ignored_predictions_filtered": float(filtered_ignored),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
    }


def evaluate_tracking(
    gt: SequenceGroundTruth,
    pred_tracks_by_frame: Dict[int, Sequence[Tuple[int, BBox]]],
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Evaluate tracker-associated outputs (MOTA, IDF1, ID switches, and track-box precision/recall).

    Methodology & Limitations:
    - Evaluated class-agnostically against UA-DETRAC ground-truth track IDs because
      the active abhineet123/ua_detrac CSV mirror collapses categories to 'vehicle'.
    - Per-frame GT-to-track assignment uses one-to-one Hungarian matching (IoU >= iou_threshold),
      matching standard CLEAR MOT per-frame localization criteria; note that standard MOTChallenge
      evalkit enforces continuity preference for previously matched IDs when IoUs tie, whereas this
      evaluator uses pure IoU-maximizing per-frame Hungarian assignment (conservative on IDSW).
    - IDF1 is computed via global trajectory co-occurrence bipartite matching (Ristani et al., 2016).
    """
    total_gt = 0
    total_pred = 0
    filtered_ignored = 0
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    matched_ious: List[float] = []

    last_pred_for_gt: Dict[int, int] = {}
    pair_matches: Dict[Tuple[int, int], int] = defaultdict(int)
    gt_counts: Dict[int, int] = defaultdict(int)
    pred_counts: Dict[int, int] = defaultdict(int)

    all_frame_indices = sorted(set(gt.frames.keys()) | set(pred_tracks_by_frame.keys()))

    for f_idx in all_frame_indices:
        gt_objs = gt.frames.get(f_idx, [])
        ig_regs = gt.ignored_regions.get(f_idx, [])
        preds, n_ign = _filter_ignored_predictions(pred_tracks_by_frame.get(f_idx, []), ig_regs)
        filtered_ignored += n_ign

        total_gt += len(gt_objs)
        total_pred += len(preds)
        for g in gt_objs:
            gt_counts[g.target_id] += 1
        for pid, _ in preds:
            pred_counts[pid] += 1

        if not gt_objs:
            fp += len(preds)
            continue
        if not preds:
            fn += len(gt_objs)
            continue

        gt_boxes = np.array([g.bbox.as_xyxy() for g in gt_objs], dtype=np.float64)
        pred_boxes = np.array([p[1].as_xyxy() for p in preds], dtype=np.float64)
        matches = _match_frame_one_to_one(gt_boxes, pred_boxes, iou_threshold=iou_threshold)

        for r, c, iou in matches:
            tp += 1
            matched_ious.append(iou)
            gid = gt_objs[r].target_id
            pid = preds[c][0]
            pair_matches[(gid, pid)] += 1
            if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                idsw += 1
            last_pred_for_gt[gid] = pid

        fn += len(gt_objs) - len(matches)
        fp += len(preds) - len(matches)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mota = 1.0 - ((fn + fp + idsw) / total_gt) if total_gt > 0 else 0.0

    gt_ids = sorted(gt_counts.keys())
    pred_ids = sorted(pred_counts.keys())
    idtp = 0
    if gt_ids and pred_ids:
        score_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                score_mat[i, j] = pair_matches.get((gid, pid), 0)
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        idtp = int(sum(score_mat[r, c] for r, c in zip(r_ind, c_ind)))

    idf1 = (2.0 * idtp / (total_gt + total_pred)) if (total_gt + total_pred) > 0 else 0.0

    return {
        "frames_evaluated": float(len(all_frame_indices)),
        "iou_threshold": float(iou_threshold),
        "total_gt_objects": float(total_gt),
        "total_predictions": float(total_pred),
        "ignored_predictions_filtered": float(filtered_ignored),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "id_switches": float(idsw),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
    }


def evaluate_detection_and_tracking(
    gt: SequenceGroundTruth,
    pred_tracks_by_frame: Dict[int, Sequence[Tuple[int, BBox]]],
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Backward-compatible alias for tracker-associated evaluation."""
    return evaluate_tracking(gt, pred_tracks_by_frame, iou_threshold=iou_threshold)
