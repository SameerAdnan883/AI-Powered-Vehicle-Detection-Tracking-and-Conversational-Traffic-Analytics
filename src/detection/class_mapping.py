"""Verified vehicle class mapping between model label spaces and system categories.

IMPORTANT ENGINEERING NOTE:
Standard COCO-pretrained YOLO models (e.g., yolo11n.pt, yolov8n.pt) detect:
  - 1: bicycle
  - 2: car
  - 3: motorcycle
  - 5: bus
  - 7: truck
COCO does NOT include a separate 'van' class (vans/minivans are typically
classified by COCO weights as 'car' or 'truck'). This module never fabricates
unsupported categories; 'van' is emitted only when running weights trained on
a label space that explicitly includes 'van' (such as UA-DETRAC fine-tuned weights).
"""

from __future__ import annotations

from typing import Dict, Optional, Set

SYSTEM_VEHICLE_CATEGORIES: Set[str] = {
    "car",
    "bus",
    "truck",
    "van",
    "motorcycle",
    "bicycle",
    "others",
}

# Canonical COCO class IDs -> System vehicle categories
COCO_VEHICLE_CLASS_MAP: Dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Canonical UA-DETRAC XML / Roboflow class names -> System vehicle categories
DETRAC_NAME_TO_SYSTEM_MAP: Dict[str, str] = {
    "car": "car",
    "bus": "bus",
    "van": "van",
    "truck": "truck",
    "others": "others",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "vehicle": "car",  # Repackaged single-class mirror fallback
}


class VehicleClassMapper:
    """Maps raw model class IDs/names into documented system vehicle categories."""

    def __init__(self, mode: str = "coco", model_names: Optional[Dict[int, str]] = None) -> None:
        self.mode = mode.lower().strip()
        self.model_names = model_names or {}

    def map_detection(self, class_id: int, raw_name: Optional[str] = None) -> Optional[str]:
        """Return the canonical system category, or None if not a supported vehicle class."""
        resolved_name = (raw_name or self.model_names.get(class_id, "")).lower().strip()

        if self.mode == "coco":
            return COCO_VEHICLE_CLASS_MAP.get(class_id)

        if self.mode in {"detrac", "ua-detrac", "custom"}:
            return DETRAC_NAME_TO_SYSTEM_MAP.get(resolved_name)

        raise ValueError(f"Unsupported class mapping mode: {self.mode}")

    def supported_categories(self) -> Set[str]:
        """Return the exact set of system categories this mapper can emit."""
        if self.mode == "coco":
            return set(COCO_VEHICLE_CLASS_MAP.values())
        if self.model_names:
            mapped = {
                DETRAC_NAME_TO_SYSTEM_MAP[name.lower().strip()]
                for name in self.model_names.values()
                if name.lower().strip() in DETRAC_NAME_TO_SYSTEM_MAP
            }
            if mapped:
                return mapped
        return {"car", "bus", "van", "others"}

    def supports_van(self) -> bool:
        """Whether the active model label space explicitly distinguishes 'van'."""
        return "van" in self.supported_categories()
