"""
detection.py
============
Real-time video detection module for the UMLC Risk Detection System.

This is "Component 2" from the design: detection that is more robust to the
small / occluded objects that standard YOLO tends to miss at level crossings
(a pedestrian partly hidden behind a stalled car, or far from the camera).

Notes on the "enhancement" implemented here
--------------------------------------------
A full custom cross-layer / part-channel attention backbone (like CLSHA-YOLOv8)
would require retraining on a labeled crossing dataset, which this prototype
does not have. As a stand-in that is honest about what it is doing, this
module instead applies test-time techniques known to materially help
small/occluded object recall with a stock YOLOv8 model:

  1. Higher inference resolution (imgsz) so small, distant objects occupy
     more pixels.
  2. Test-time augmentation (multi-scale + flip ensembling via `augment=True`)
     which specifically helps recall on small/occluded instances.
  3. A lower confidence threshold combined with class-aware NMS, so partially
     occluded detections are not filtered out as aggressively.

For a full paper submission, replace `EnhancedCrossingDetector._infer()` with
a fine-tuned model (optionally with an added cross-layer attention module in
the YOLO neck) trained on your own annotated crossing footage.
"""

from dataclasses import dataclass, field
from typing import List
import numpy as np

from ultralytics import YOLO

# COCO classes relevant to a level crossing scene
RELEVANT_CLASSES = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class DetectionResult:
    frame_index: int
    people_count: int
    vehicle_count: int
    min_confidence: float
    max_confidence: float
    boxes: List[dict] = field(default_factory=list)  # [{cls, conf, xyxy}]
    small_object_count: int = 0  # objects under an area threshold - proxy for "hard" detections


class EnhancedCrossingDetector:
    """
    Wraps a YOLOv8 model with settings tuned for small / occluded object
    recall, and produces a compact feature summary used downstream by the
    fusion module (rather than raw pixels).
    """

    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.25,
                 imgsz: int = 960, small_object_area_frac: float = 0.01,
                 use_augmentation: bool = True):
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.small_object_area_frac = small_object_area_frac
        self.use_augmentation = use_augmentation

    def _infer(self, frame: np.ndarray):
        return self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            classes=list(RELEVANT_CLASSES.keys()),
            augment=self.use_augmentation,
            verbose=False,
        )[0]

    def detect(self, frame: np.ndarray, frame_index: int = 0) -> DetectionResult:
        h, w = frame.shape[:2]
        frame_area = h * w
        result = self._infer(frame)

        people, vehicles, boxes, small_count = 0, 0, [], 0
        confs = []

        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = box.xyxy.cpu().numpy().flatten().tolist()
            confs.append(conf)

            x1, y1, x2, y2 = xyxy
            area_frac = ((x2 - x1) * (y2 - y1)) / frame_area
            if area_frac < self.small_object_area_frac:
                small_count += 1

            cls_name = RELEVANT_CLASSES.get(cls_id, "other")
            if cls_name == "person":
                people += 1
            elif cls_name in ("car", "motorcycle", "bus", "truck"):
                vehicles += 1

            boxes.append({"cls": cls_name, "conf": conf, "xyxy": xyxy})

        return DetectionResult(
            frame_index=frame_index,
            people_count=people,
            vehicle_count=vehicles,
            min_confidence=min(confs) if confs else 0.0,
            max_confidence=max(confs) if confs else 0.0,
            boxes=boxes,
            small_object_count=small_count,
        )
