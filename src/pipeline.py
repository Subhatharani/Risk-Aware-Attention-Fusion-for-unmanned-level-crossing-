"""
pipeline.py
===========
Orchestrates the full system, frame by frame:

  video frame -> EnhancedCrossingDetector -> detection features   \\
                                                                     -> RiskAwareAttentionFusion -> risk score -> tiered alert
  (crossing_id, time) -> HistoricalRiskModel -> historical features /

This is "Component 3" (predictive, not reactive) made concrete: the alert
tiering below fires on a continuously updated risk score, not only on a
binary "someone is on the tracks" detection.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from .detection import EnhancedCrossingDetector, DetectionResult
from .risk_model import HistoricalRiskModel, HistoricalRiskFeatures
from .fusion import RiskAwareAttentionFusion


ALERT_TIERS = [
    (0.0, 0.3, "NONE"),
    (0.3, 0.55, "ADVISORY"),      # mild - log only
    (0.55, 0.75, "WARNING"),      # moderate - visible/audible alert
    (0.75, 1.01, "CRITICAL"),     # severe - targeted alarm + GSM-style emergency alert
]


def risk_to_alert_tier(risk: float) -> str:
    for lo, hi, tier in ALERT_TIERS:
        if lo <= risk < hi:
            return tier
    return "CRITICAL"


def detection_to_feature_vector(det: DetectionResult, barrier_down: bool,
                                 max_people_norm: int = 10, max_vehicle_norm: int = 5) -> np.ndarray:
    people_norm = min(det.people_count / max_people_norm, 1.0)
    vehicle_norm = min(det.vehicle_count / max_vehicle_norm, 1.0)
    total_boxes = max(len(det.boxes), 1)
    small_frac = det.small_object_count / total_boxes
    return np.array([
        people_norm,
        vehicle_norm,
        small_frac,
        det.min_confidence,
        1.0 if barrier_down else 0.0,
    ], dtype=np.float32)


def historical_to_feature_vector(hist: HistoricalRiskFeatures,
                                  max_incidents: int = 15, max_footfall: int = 500,
                                  max_train_freq: float = 8.0) -> np.ndarray:
    return np.array([
        hist.base_risk_score,
        min(hist.historical_incidents_5yr / max_incidents, 1.0),
        min(hist.avg_daily_footfall / max_footfall, 1.0),
        min(hist.avg_train_frequency_per_hour / max_train_freq, 1.0),
    ], dtype=np.float32)


@dataclass
class RiskAssessment:
    frame_index: int
    risk_score: float
    alert_tier: str
    w_detection: float
    w_history: float
    people_count: int
    vehicle_count: int


class UMLCRiskPipeline:
    def __init__(self, historical_csv_path: str, yolo_model: str = "yolov8n.pt",
                 fusion_model: RiskAwareAttentionFusion = None):
        self.detector = EnhancedCrossingDetector(model_name=yolo_model)
        self.risk_model = HistoricalRiskModel(historical_csv_path)
        self.fusion = fusion_model if fusion_model is not None else RiskAwareAttentionFusion()
        self.fusion.eval()

    def assess_frame(self, frame: np.ndarray, frame_index: int, crossing_id: str,
                      hour_of_day: int, day_of_week: int, barrier_down: bool) -> RiskAssessment:
        det = self.detector.detect(frame, frame_index=frame_index)
        hist = self.risk_model.get_risk_features(crossing_id, hour_of_day, day_of_week)

        det_vec = detection_to_feature_vector(det, barrier_down)
        hist_vec = historical_to_feature_vector(hist)

        risk, (w_det, w_hist) = self.fusion.predict(det_vec, hist_vec)
        tier = risk_to_alert_tier(risk)

        return RiskAssessment(
            frame_index=frame_index,
            risk_score=risk,
            alert_tier=tier,
            w_detection=w_det,
            w_history=w_hist,
            people_count=det.people_count,
            vehicle_count=det.vehicle_count,
        )
