# UMLC Risk Detection System (Prototype)

A real-time risk detection system for **U**nmanned **L**evel **C**rossings (UMLCs) that
fuses video-based detection with historical statistical accident-risk data through a
**Risk-Aware Attention Fusion (RAAF)** module — producing a predictive, continuously
updated risk score instead of a reactive presence/absence alert.

This prototype implements all four components discussed in the design:

| # | Component | File |
|---|-----------|------|
| 1 | **Named fusion architecture** — Risk-Aware Attention Fusion (RAAF) module | `src/fusion.py` |
| 2 | **Small/occluded object detection fix** — enhanced YOLOv8 inference settings | `src/detection.py` |
| 3 | **Predictive, not reactive** — continuous risk score + tiered alerts | `src/pipeline.py` |
| 4 | **Rigorous comparative evaluation** — vs. detection-only and naive-fusion baselines | `src/evaluate.py` |

## How it works (pipeline)

```
                 [Video Frame]
                      |
                      v
        EnhancedCrossingDetector (YOLOv8, tuned for
        small/occluded objects: higher imgsz, TTA,
        lower conf threshold)
                      |
              detection features (5-dim)
                      |
                      v
        +-------------------------------+          historical features (4-dim)
        |  Risk-Aware Attention Fusion  | <----------------------------------------
        |  (learns, per-instant, how    |          HistoricalRiskModel
        |  much to trust detection vs.  |          (crossing_id, hour, day ->
        |  historical risk)             |           base_risk_score, incidents,
        +-------------------------------+           footfall, train frequency)
                      |
              fused risk score (0-1)
                      |
                      v
              Tiered alert (NONE / ADVISORY / WARNING / CRITICAL)
```

## Why this isn't just "we combined two things"

The `RiskAwareAttentionFusion` module (`src/fusion.py`) doesn't average or concatenate
the two signals. It runs a small attention network that looks at **both** the live
detection and the historical risk features together, and decides how much to trust
each one *for this specific situation* — e.g. it learns to discount historical risk
when the crossing is clearly empty, and to weight detection confidence down (raising
risk) when an object is likely occluded rather than truly absent.

`src/evaluate.py` proves this matters by benchmarking three variants on the same
synthetic-but-logically-grounded test set:

1. **Detection-only** — ignores historical data entirely (represents most existing
   camera-based crossing papers)
2. **Naive fusion** — fixed 50/50 average of detection + history (represents "we
   combined two data sources" without real innovation)
3. **Risk-Aware Attention Fusion (ours)** — the trained model above

On the bundled synthetic benchmark, RAAF outperforms both baselines across every
metric (accuracy, precision, recall, F1, and MAE against continuous ground truth) —
see sample output below.

## ⚠️ What's real vs. what's a placeholder in this prototype

Be upfront about this in your paper's methodology section:

- **Detection (`detection.py`)**: Uses a real, pretrained YOLOv8n model (COCO
  weights) — actual working object detection, not simulated. The "small/occluded
  object enhancement" is currently test-time techniques (higher resolution, test-time
  augmentation, lower confidence threshold), not a retrained custom backbone. For a
  full paper, fine-tune on your own annotated crossing footage and consider adding a
  cross-layer/part-channel attention block to the YOLO neck (see CLSHA-YOLOv8 in your
  literature review) for a stronger, retrained version of this claim.
- **Historical risk data (`data/historical_risk_data.csv`)**: SYNTHETIC placeholder
  data for demonstration. Replace with real historical incident/near-miss/footfall
  data for your target crossings — the `HistoricalRiskModel` interface stays the same.
  **UPDATE: `src/real_risk_model.py` now contains a REAL alternative** — the actual
  published logistic regression from Chhotu & Suman (2023), *Infrastructures* 8(6),
  101 (open access, CC BY 4.0), fit on 225 real unmanned/manned level crossings in
  Indian Railways' Northern zone (2006–2021, RTI Act-sourced data). Use
  `real_risk_model.base_risk_score_from_real_model()` in place of the synthetic CSV
  lookup wherever you want a citable, real base_risk_score. Read the caveats at the
  top of that file carefully — it's a *severity* model (P(fatal | accident occurs)),
  not an incidence model, and is specific to the Northern zone's 2006–2021 data. Cite
  the paper if you use it.
- **Fusion module (`fusion.py`)**: Real, working, trainable PyTorch module — this is
  your actual architectural contribution and is not a placeholder.
- **Evaluation (`evaluate.py`)**: Uses a synthetic labeled dataset with a
  logically-grounded (not random) ground-truth function, since no real labeled
  crossing dataset is available in this environment. Replace `generate_synthetic_dataset()`
  with real labeled data (detection features + historical features -> actual
  incident/near-miss outcome) for your final paper results.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train and evaluate the fusion module (the core experiment for your paper)

```bash
python -m src.evaluate
```

Prints a comparison table (accuracy/precision/recall/F1/MAE) for all three variants
and saves the trained model to `outputs/risk_aware_attention_fusion.pt`.

Sample output:
```
Model                                 MAE (continuous risk)     Accuracy     Precision    Recall       F1
------------------------------------------------------------------------------------------------------------
1. Detection-only (baseline)          0.0807                    0.8880       0.4828       0.6542       0.5556
2. Naive fusion (baseline)            0.1612                    0.7900       0.2980       0.7103       0.4199
3. Risk-Aware Attention Fusion (ours) 0.0203                    0.9780       0.8632       0.9439       0.9018
```

### 2. Run the simulation demo (no video needed)

```bash
python demo.py --simulate
```

Runs five hand-crafted scenarios (empty crossing, pedestrian with barrier up/down,
occluded pedestrian at a high-risk site, stalled vehicle) through the trained fusion
model and prints the risk score, alert tier, and attention weights for each — a quick
way to sanity-check and demo the model's behavior without any footage.

### 3. Run on real video

```bash
python demo.py --video path/to/crossing_footage.mp4 --crossing_id XLC001 --hour 17 --day 0
```

Runs the real YOLOv8 detector frame-by-frame on your video, fuses with historical
data for the given crossing/time, and produces:
- `outputs/risk_log.csv` — per-frame risk score, alert tier, attention weights, counts
- `outputs/risk_timeline.png` — risk score over time plot

## Project structure

```
umlc_risk_detection/
├── README.md
├── requirements.txt
├── demo.py                       # CLI entry point (video mode + simulation mode)
├── data/
│   └── historical_risk_data.csv  # SYNTHETIC placeholder historical risk data
├── src/
│   ├── detection.py              # Component 2: enhanced YOLOv8 detection
│   ├── risk_model.py             # Historical statistical risk lookup
│   ├── fusion.py                 # Component 1: Risk-Aware Attention Fusion (core contribution)
│   ├── pipeline.py               # Component 3: end-to-end pipeline + tiered alerts
│   └── evaluate.py               # Component 4: comparative evaluation
└── outputs/                      # Generated: trained weights, logs, plots
```

## Extending this for your actual paper submission

1. Replace `data/historical_risk_data.csv` with real historical accident/near-miss
   data for your target crossings.
2. Collect and annotate real crossing video (even a modest dataset — 500-1000 labeled
   frames — is enough to fine-tune YOLOv8 and get real accuracy numbers instead of
   using stock COCO weights).
3. Replace `generate_synthetic_dataset()` in `evaluate.py` with real labeled
   detection+history -> outcome data once you have it, and re-run the comparison.
4. Optionally add the cross-layer attention enhancement to the YOLO backbone itself
   (rather than only test-time tricks) if you want the small/occluded object claim to
   be a retrained architectural contribution rather than an inference-time one.
5. Wire `risk_to_alert_tier()` in `pipeline.py` to an actual output (speaker/light/GSM
   module on real hardware) to close the loop into a deployable system.
