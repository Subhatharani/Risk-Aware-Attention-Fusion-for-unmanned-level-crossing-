"""
demo.py
=======
End-to-end demo of the UMLC Risk Detection System.

Two modes:

1. VIDEO MODE (real detection):
     python demo.py --video path/to/crossing_footage.mp4 --crossing_id XLC001
   Runs the actual enhanced YOLO detector on your video, frame by frame,
   fused with historical risk data, producing a risk-score-over-time plot
   and a CSV log of every frame's risk score / alert tier.

2. SIMULATION MODE (no video needed - useful for quickly sanity-checking
   the fusion logic and alert tiering without any footage):
     python demo.py --simulate
   Feeds hand-crafted scenarios (empty crossing, pedestrian with barrier up,
   pedestrian with barrier down, occluded pedestrian at a high-risk crossing,
   etc.) through the SAME pipeline and prints the resulting risk scores and
   alert tiers, so you can see the attention module's behavior directly.
"""

import argparse
import os
import csv
import numpy as np

from src.pipeline import UMLCRiskPipeline, detection_to_feature_vector, historical_to_feature_vector, risk_to_alert_tier
from src.fusion import RiskAwareAttentionFusion
from src.evaluate import train_attention_fusion, generate_synthetic_dataset


def load_trained_fusion_model(weights_path: str = "outputs/risk_aware_attention_fusion.pt") -> RiskAwareAttentionFusion:
    import torch
    model = RiskAwareAttentionFusion()
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path))
        print(f"Loaded trained fusion weights from {weights_path}")
    else:
        print("No trained weights found - training a fresh Risk-Aware Attention Fusion model on synthetic data...")
        det, hist, y = generate_synthetic_dataset(n_samples=3000)
        model = train_attention_fusion(det, hist, y)
        os.makedirs(os.path.dirname(weights_path), exist_ok=True)
        import torch as _torch
        _torch.save(model.state_dict(), weights_path)
    model.eval()
    return model


def run_video_mode(video_path: str, crossing_id: str, historical_csv: str,
                    hour_of_day: int, day_of_week: int, sample_every_n_frames: int = 5):
    import cv2

    fusion_model = load_trained_fusion_model()
    pipeline = UMLCRiskPipeline(historical_csv, fusion_model=fusion_model)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    os.makedirs("outputs", exist_ok=True)
    log_path = "outputs/risk_log.csv"
    risk_history = []

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "risk_score", "alert_tier", "w_detection", "w_history",
                          "people_count", "vehicle_count"])

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every_n_frames == 0:
                # Barrier state is a placeholder heuristic here (real deployment:
                # read from the ESP32/servo controller state, or detect the
                # barrier arm itself as an additional YOLO class).
                barrier_down = True

                assessment = pipeline.assess_frame(
                    frame, frame_idx, crossing_id, hour_of_day, day_of_week, barrier_down
                )
                writer.writerow([assessment.frame_index, f"{assessment.risk_score:.4f}",
                                  assessment.alert_tier, f"{assessment.w_detection:.3f}",
                                  f"{assessment.w_history:.3f}", assessment.people_count,
                                  assessment.vehicle_count])
                risk_history.append(assessment.risk_score)

                if assessment.alert_tier != "NONE":
                    print(f"[frame {frame_idx}] risk={assessment.risk_score:.2f} "
                          f"tier={assessment.alert_tier} "
                          f"(w_det={assessment.w_detection:.2f}, w_hist={assessment.w_history:.2f}) "
                          f"people={assessment.people_count} vehicles={assessment.vehicle_count}")
            frame_idx += 1

    cap.release()
    print(f"\nProcessed {frame_idx} frames. Risk log saved to {log_path}")

    if risk_history:
        _plot_risk_history(risk_history)


def _plot_risk_history(risk_history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4))
    plt.plot(risk_history, label="Fused risk score")
    for lo, hi, tier in [(0.3, 0.3, None), (0.55, 0.55, None), (0.75, 0.75, None)]:
        plt.axhline(lo, color="gray", linestyle="--", linewidth=0.7)
    plt.ylim(0, 1)
    plt.xlabel("Sampled frame index")
    plt.ylabel("Risk score")
    plt.title("UMLC Risk Score Over Time")
    plt.legend()
    plt.tight_layout()
    out_path = "outputs/risk_timeline.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved risk timeline plot to {out_path}")


def run_simulation_mode(historical_csv: str):
    from src.risk_model import HistoricalRiskModel

    fusion_model = load_trained_fusion_model()
    hist_model = HistoricalRiskModel(historical_csv)

    print("\n--- Simulated scenarios through the full RAAF pipeline ---\n")

    scenarios = [
        {
            "name": "Empty crossing, barrier down, high-risk site/time",
            "det": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "hist": historical_to_feature_vector(hist_model.get_risk_features("XLC003", 17, 0)),
        },
        {
            "name": "Pedestrian clearly visible, barrier UP (low danger)",
            "det": np.array([0.3, 0.0, 0.0, 0.9, 0.0], dtype=np.float32),
            "hist": historical_to_feature_vector(hist_model.get_risk_features("XLC002", 12, 0)),
        },
        {
            "name": "Pedestrian clearly visible, barrier DOWN (danger)",
            "det": np.array([0.3, 0.0, 0.0, 0.9, 1.0], dtype=np.float32),
            "hist": historical_to_feature_vector(hist_model.get_risk_features("XLC001", 17, 0)),
        },
        {
            "name": "Partially occluded pedestrian, barrier DOWN, high-risk historical site",
            "det": np.array([0.2, 0.1, 0.7, 0.35, 1.0], dtype=np.float32),
            "hist": historical_to_feature_vector(hist_model.get_risk_features("XLC003", 8, 0)),
        },
        {
            "name": "Stalled vehicle directly on tracks, barrier DOWN",
            "det": np.array([0.0, 0.6, 0.0, 0.85, 1.0], dtype=np.float32),
            "hist": historical_to_feature_vector(hist_model.get_risk_features("XLC001", 19, 0)),
        },
    ]

    for s in scenarios:
        risk, (w_det, w_hist) = fusion_model.predict(s["det"], s["hist"])
        tier = risk_to_alert_tier(risk)
        print(f"{s['name']}")
        print(f"    -> risk={risk:.3f}  tier={tier}  (trust: detection={w_det:.2f}, history={w_hist:.2f})\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UMLC Risk Detection System demo")
    parser.add_argument("--video", type=str, default=None, help="Path to crossing video file")
    parser.add_argument("--crossing_id", type=str, default="XLC001")
    parser.add_argument("--hour", type=int, default=17)
    parser.add_argument("--day", type=int, default=0, help="0=Monday ... 6=Sunday")
    parser.add_argument("--historical_csv", type=str, default="data/historical_risk_data.csv")
    parser.add_argument("--simulate", action="store_true", help="Run without video, using hand-crafted scenarios")
    args = parser.parse_args()

    if args.simulate or not args.video:
        run_simulation_mode(args.historical_csv)
    else:
        run_video_mode(args.video, args.crossing_id, args.historical_csv, args.hour, args.day)
