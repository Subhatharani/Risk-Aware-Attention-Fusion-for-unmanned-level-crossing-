"""
evaluate.py
===========
Component 4: rigorous comparative evaluation.

Since we don't have a labeled real-world crossing video dataset in this
prototype, this script generates a SYNTHETIC but logically-grounded scenario
dataset with known ground-truth risk, and benchmarks three variants:

  1. detection_only_risk   - ignores historical statistical data
  2. naive_fusion_risk     - fixed 50/50 average of detection + history
  3. RiskAwareAttentionFusion (trained) - learned, situational fusion

The synthetic ground truth is deliberately built so that the "correct" risk
is NOT a fixed linear blend of the two signals - it depends on which signal
is more informative in each situation (e.g. an empty, barrier-down crossing
is low risk no matter what history says; a partially-occluded pedestrian
near the barrier is higher risk than raw detection confidence alone would
suggest). This is exactly the situational adaptivity that motivates the
attention module, and is what the comparison table below is designed to
expose.

Replace `generate_synthetic_dataset()` with real labeled crossing data
(actual incidents / near-misses matched to detection + historical features)
once available.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error

from .fusion import RiskAwareAttentionFusion, detection_only_risk, naive_fusion_risk


def _true_risk(det_vec: np.ndarray, hist_vec: np.ndarray) -> float:
    """Ground-truth risk generating function for synthetic data (not seen by any model)."""
    people_norm, vehicle_norm, small_frac, min_conf, barrier_down = det_vec
    base_risk, incidents_norm, footfall_norm, train_freq_norm = hist_vec

    presence = max(people_norm, vehicle_norm)

    if presence < 0.05:
        # Nothing detected: risk is low regardless of history, UNLESS occlusion
        # is plausible (barrier down + historically high-incident site), in
        # which case an undetected person is a realistic possibility.
        occlusion_risk = 0.4 * small_frac * barrier_down * base_risk
        return float(np.clip(0.05 + occlusion_risk, 0, 1))

    if barrier_down > 0.5:
        # Someone/something present while barrier is down: genuinely dangerous,
        # amplified by low detection confidence (occlusion) and site history.
        risk = 0.5 * presence + 0.2 * (1 - min_conf) + 0.2 * base_risk + 0.1 * train_freq_norm
        return float(np.clip(risk, 0, 1))

    # Presence detected but barrier up: moderate, mostly detection-driven
    risk = 0.35 * presence + 0.15 * base_risk
    return float(np.clip(risk, 0, 1))


def generate_synthetic_dataset(n_samples: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    det_feats, hist_feats, labels = [], [], []

    for _ in range(n_samples):
        people_norm = rng.random() if rng.random() < 0.6 else 0.0
        vehicle_norm = rng.random() * 0.5 if rng.random() < 0.3 else 0.0
        small_frac = rng.random() if (people_norm > 0 or vehicle_norm > 0) else 0.0
        min_conf = rng.uniform(0.3, 0.95)
        barrier_down = float(rng.random() < 0.4)

        base_risk = rng.random()
        incidents_norm = rng.random()
        footfall_norm = rng.random()
        train_freq_norm = rng.random()

        d = np.array([people_norm, vehicle_norm, small_frac, min_conf, barrier_down], dtype=np.float32)
        h = np.array([base_risk, incidents_norm, footfall_norm, train_freq_norm], dtype=np.float32)

        y = _true_risk(d, h)

        det_feats.append(d)
        hist_feats.append(h)
        labels.append(y)

    return (np.array(det_feats, dtype=np.float32),
            np.array(hist_feats, dtype=np.float32),
            np.array(labels, dtype=np.float32))


def train_attention_fusion(train_det, train_hist, train_y, epochs: int = 200, lr: float = 1e-2) -> RiskAwareAttentionFusion:
    model = RiskAwareAttentionFusion()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    det_t = torch.tensor(train_det)
    hist_t = torch.tensor(train_hist)
    y_t = torch.tensor(train_y).unsqueeze(-1)

    model.train()
    for epoch in range(epochs):
        opt.zero_grad()
        pred, _ = model(det_t, hist_t)
        loss = loss_fn(pred, y_t)
        loss.backward()
        opt.step()

    model.eval()
    return model


def _binary(scores, threshold=0.5):
    return (np.array(scores) >= threshold).astype(int)


def evaluate_all(n_train: int = 3000, n_test: int = 1000, seed: int = 7):
    train_det, train_hist, train_y = generate_synthetic_dataset(n_train, seed=seed)
    test_det, test_hist, test_y = generate_synthetic_dataset(n_test, seed=seed + 1)

    print(f"Training RiskAwareAttentionFusion on {n_train} synthetic samples...")
    model = train_attention_fusion(train_det, train_hist, train_y)

    # --- Run all three variants on the held-out test set ---
    pred_detection_only = np.array([detection_only_risk(d) for d in test_det])
    pred_naive_fusion = np.array([naive_fusion_risk(d, h) for d, h in zip(test_det, test_hist)])

    with torch.no_grad():
        pred_attention, _ = model(torch.tensor(test_det), torch.tensor(test_hist))
        pred_attention = pred_attention.squeeze(-1).numpy()

    true_binary = _binary(test_y)
    results = {}
    for name, preds in [
        ("1. Detection-only (baseline)", pred_detection_only),
        ("2. Naive fusion (baseline)", pred_naive_fusion),
        ("3. Risk-Aware Attention Fusion (ours)", pred_attention),
    ]:
        pred_binary = _binary(preds)
        results[name] = {
            "MAE (continuous risk)": mean_absolute_error(test_y, preds),
            "Accuracy": accuracy_score(true_binary, pred_binary),
            "Precision": precision_score(true_binary, pred_binary, zero_division=0),
            "Recall": recall_score(true_binary, pred_binary, zero_division=0),
            "F1": f1_score(true_binary, pred_binary, zero_division=0),
        }

    return results, model


def print_results_table(results: dict):
    metrics = ["MAE (continuous risk)", "Accuracy", "Precision", "Recall", "F1"]
    col_width = 26
    header = "Model".ljust(38) + "".join(m.ljust(col_width) for m in metrics)
    print(header)
    print("-" * len(header))
    for name, vals in results.items():
        row = name.ljust(38) + "".join(f"{vals[m]:.4f}".ljust(col_width) for m in metrics)
        print(row)


if __name__ == "__main__":
    import os
    results, model = evaluate_all()
    print()
    print_results_table(results)
    os.makedirs("outputs", exist_ok=True)
    torch.save(model.state_dict(), "outputs/risk_aware_attention_fusion.pt")
    print("\nSaved trained fusion model to outputs/risk_aware_attention_fusion.pt")
