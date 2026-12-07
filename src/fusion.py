"""
fusion.py
=========
The Risk-Aware Attention Fusion (RAAF) module.

This is the named architectural contribution (Component 1 / the "brain" of
the system). It fuses:
  - live detection features (from detection.py)
  - historical statistical risk features (from risk_model.py)

into a single, continuously-updated risk score - and it does so by LEARNING
how much to trust each source given the current situation, rather than
averaging or concatenating them (naive fusion), or ignoring history entirely
(detection-only baseline).

Three variants are implemented side by side so you can run the exact
ablation your evaluation section needs:

  1. detection_only_risk()   -> baseline: ignores historical data entirely
  2. naive_fusion_risk()     -> baseline: fixed-weight average of the two
  3. RiskAwareAttentionFusion (the actual model) -> learned, input-dependent
     attention weights over the two signals

Feature vectors
----------------
Detection feature vector (5-dim), all normalized to roughly [0, 1]:
  [people_count_norm, vehicle_count_norm, small_object_frac,
   min_confidence, barrier_down_flag]

Historical feature vector (4-dim), all normalized to roughly [0, 1]:
  [base_risk_score, incidents_norm, footfall_norm, train_freq_norm]
"""

import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def detection_only_risk(detection_feats: np.ndarray) -> float:
    """Baseline 1: risk based purely on what the camera sees right now."""
    people_norm, vehicle_norm, small_frac, min_conf, barrier_down = detection_feats
    score = 0.6 * people_norm + 0.3 * vehicle_norm + 0.1 * barrier_down
    return float(np.clip(score, 0, 1))


def naive_fusion_risk(detection_feats: np.ndarray, historical_feats: np.ndarray,
                       weight_detection: float = 0.5) -> float:
    """Baseline 2: fixed-weight linear combination - no situational adaptivity."""
    det_score = detection_only_risk(detection_feats)
    hist_score = historical_feats[0]  # base_risk_score
    score = weight_detection * det_score + (1 - weight_detection) * hist_score
    return float(np.clip(score, 0, 1))


# ---------------------------------------------------------------------------
# The actual contribution: Risk-Aware Attention Fusion
# ---------------------------------------------------------------------------

class RiskAwareAttentionFusion(nn.Module):
    """
    Learns, per-instant, how much weight to give the live-detection signal
    vs. the historical-statistical signal, conditioned on both.

    Architecture:
      det_feats (5)  --\\
                         --> concat(9) -> MLP -> softmax(2) attention weights
      hist_feats (4) --/                              |
                                                        v
      fused_risk = w_det * det_embed + w_hist * hist_embed  -> sigmoid -> risk in [0,1]
    """

    def __init__(self, det_dim: int = 5, hist_dim: int = 4, hidden_dim: int = 16):
        super().__init__()
        self.det_embed = nn.Sequential(nn.Linear(det_dim, hidden_dim), nn.ReLU())
        self.hist_embed = nn.Sequential(nn.Linear(hist_dim, hidden_dim), nn.ReLU())

        # Attention weight generator: looks at BOTH signals to decide who to trust
        self.attn = nn.Sequential(
            nn.Linear(det_dim + hist_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),  # 2 logits: [trust_detection, trust_history]
        )

        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, det_feats: torch.Tensor, hist_feats: torch.Tensor):
        """
        det_feats:  (B, det_dim)
        hist_feats: (B, hist_dim)
        Returns: fused_risk (B, 1), attn_weights (B, 2) [w_det, w_hist]
        """
        concat = torch.cat([det_feats, hist_feats], dim=-1)
        attn_logits = self.attn(concat)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, 2)

        d_emb = self.det_embed(det_feats)     # (B, hidden)
        h_emb = self.hist_embed(hist_feats)   # (B, hidden)

        w_det = attn_weights[:, 0:1]
        w_hist = attn_weights[:, 1:2]
        fused_emb = w_det * d_emb + w_hist * h_emb

        risk = self.output_head(fused_emb)  # (B, 1)
        return risk, attn_weights

    @torch.no_grad()
    def predict(self, det_feats: np.ndarray, hist_feats: np.ndarray):
        """Convenience single-sample inference -> (risk: float, attn: (w_det, w_hist))"""
        d = torch.tensor(det_feats, dtype=torch.float32).unsqueeze(0)
        h = torch.tensor(hist_feats, dtype=torch.float32).unsqueeze(0)
        risk, attn = self.forward(d, h)
        return float(risk.item()), (float(attn[0, 0]), float(attn[0, 1]))
