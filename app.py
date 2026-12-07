"""
app.py
======
Streamlit front-end for the UMLC Risk Detection System (RAAF).

Run from the project root:
    streamlit run app.py

Tabs
----
1. Overview            - pipeline, status of every component (real vs. placeholder)
2. Scenario Simulator  - preset / custom feature vectors through the trained RAAF model,
                         with baselines and an attention sensitivity sweep
3. Video Analysis      - real YOLOv8 detection on an uploaded / bundled video, fused with
                         historical risk frame by frame
4. Historical Risk     - the historical CSV and the published Chhotu & Suman (2023)
                         logistic regression, with per-term contributions
5. Evaluation          - detection-only vs. naive fusion vs. RAAF on the synthetic benchmark
6. Limitations         - what is and is not validated (viva-ready)
"""

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.fusion import RiskAwareAttentionFusion, detection_only_risk, naive_fusion_risk
from src.pipeline import (
    ALERT_TIERS,
    UMLCRiskPipeline,
    detection_to_feature_vector,
    historical_to_feature_vector,
    risk_to_alert_tier,
)
from src.risk_model import HistoricalRiskModel
from src.real_risk_model import COEFFICIENTS, FIELD_TO_COEFF_KEY, RealCrossingConditions
from src.evaluate import evaluate_all, generate_synthetic_dataset, train_attention_fusion

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #
BASE = Path(__file__).resolve().parent
HIST_CSV = BASE / "data" / "historical_risk_data.csv"
WEIGHTS = BASE / "outputs" / "risk_aware_attention_fusion.pt"
YOLO_WEIGHTS = BASE / "yolov8n.pt"
SAMPLE_VIDEO = BASE / "crossing_clip.mp4.f399.mp4"

TIER_COLORS = {"NONE": "#2e7d32", "ADVISORY": "#f9a825", "WARNING": "#ef6c00", "CRITICAL": "#c62828"}
TIER_ORDER = ["NONE", "ADVISORY", "WARNING", "CRITICAL"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

DET_FEATURE_NAMES = ["People (norm)", "Vehicles (norm)", "Small-object fraction",
                     "Min confidence", "Barrier down"]
HIST_FEATURE_NAMES = ["Base risk score", "Incidents (norm)", "Footfall (norm)", "Train freq (norm)"]

st.set_page_config(page_title="UMLC Risk Detection (RAAF)", page_icon="🚆", layout="wide")


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading RAAF fusion model...")
def load_fusion() -> RiskAwareAttentionFusion:
    """Load saved RAAF weights; if missing, train on the synthetic set (as demo.py does)."""
    model = RiskAwareAttentionFusion()
    if WEIGHTS.exists():
        model.load_state_dict(torch.load(str(WEIGHTS), map_location="cpu"))
    else:
        det, hist, y = generate_synthetic_dataset(n_samples=3000)
        model = train_attention_fusion(det, hist, y)
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), str(WEIGHTS))
    model.eval()
    return model


@st.cache_resource(show_spinner="Loading YOLOv8 detector...")
def load_pipeline() -> UMLCRiskPipeline:
    yolo = str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolov8n.pt"  # auto-downloads if absent
    return UMLCRiskPipeline(str(HIST_CSV), yolo_model=yolo, fusion_model=load_fusion())


@st.cache_resource
def load_hist_model() -> HistoricalRiskModel:
    return HistoricalRiskModel(str(HIST_CSV))


@st.cache_data
def load_hist_df() -> pd.DataFrame:
    return pd.read_csv(HIST_CSV)


@st.cache_data(show_spinner="Training RAAF and evaluating baselines...")
def run_benchmark(n_train: int, n_test: int) -> pd.DataFrame:
    results, _ = evaluate_all(n_train=n_train, n_test=n_test)
    return pd.DataFrame(results).T


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def tier_badge(tier: str) -> str:
    return (f"<span style='background:{TIER_COLORS[tier]};color:white;padding:4px 14px;"
            f"border-radius:14px;font-weight:700;font-size:1.1rem'>{tier}</span>")


def risk_bar(risk: float, tier: str) -> str:
    """HTML bar showing the score with the 3 project thresholds marked."""
    marks = "".join(
        f"<div style='position:absolute;left:{t*100}%;top:0;bottom:0;width:2px;background:#555'></div>"
        for t in (0.30, 0.55, 0.75)
    )
    return (
        "<div style='position:relative;height:26px;border-radius:13px;"
        "background:linear-gradient(90deg,#c8e6c9 0%,#c8e6c9 30%,#fff3c4 30%,#fff3c4 55%,"
        "#ffe0b2 55%,#ffe0b2 75%,#ffcdd2 75%,#ffcdd2 100%);overflow:hidden'>"
        f"{marks}"
        f"<div style='position:absolute;left:{risk*100}%;top:2px;width:14px;height:22px;"
        f"margin-left:-7px;border-radius:7px;background:{TIER_COLORS[tier]};"
        "border:2px solid white'></div></div>"
        "<div style='display:flex;justify-content:space-between;font-size:0.75rem;color:#777'>"
        "<span>0</span><span style='margin-left:20%'>0.30</span><span>0.55</span>"
        "<span>0.75</span><span>1</span></div>"
    )


def show_assessment(risk: float, w_det: float, w_hist: float):
    tier = risk_to_alert_tier(risk)
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Risk score", f"{risk:.3f}")
    c2.markdown("**Alert tier**")
    c2.markdown(tier_badge(tier), unsafe_allow_html=True)
    c3.markdown("**Attention weights** (relative contribution of each stream)")
    c3.progress(w_det, text=f"Detection  {w_det:.2f}")
    c3.progress(w_hist, text=f"History  {w_hist:.2f}")
    st.markdown(risk_bar(risk, tier), unsafe_allow_html=True)


def plot_timeline(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.6))
    for lo, hi, tier in ALERT_TIERS:
        ax.axhspan(lo, min(hi, 1.0), color=TIER_COLORS[tier], alpha=0.10)
    ax.plot(df["time_s"], df["risk_score"], color="#1565c0", linewidth=1.8, label="Fused risk score")
    ax.set_ylim(0, 1)
    ax.set_xlim(df["time_s"].min(), max(df["time_s"].max(), df["time_s"].min() + 1e-6))
    ax.set_xlabel("Video time (s)")
    ax.set_ylabel("Risk score")
    ax.set_title("Risk score over time (shaded bands = project alert tiers)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def draw_boxes(frame_bgr: np.ndarray, boxes: list) -> np.ndarray:
    import cv2

    img = frame_bgr.copy()
    for b in boxes:
        x1, y1, x2, y2 = [int(v) for v in b["xyxy"]]
        color = (255, 120, 30) if b["cls"] == "person" else (40, 160, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{b['cls']} {b['conf']:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _can_read_video(path: str) -> bool:
    import cv2
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return bool(ok)


def _ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # optional: pip install imageio-ffmpeg
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ensure_readable_video(path: str):
    """
    Return a path OpenCV can decode. Many OpenCV builds cannot decode AV1/HEVC (e.g. YouTube
    downloads), so if the first frame can't be read we transcode to H.264 (max 960 px wide).
    Returns None if the video is unreadable and no ffmpeg is available.
    """
    if _can_read_video(path):
        return path
    exe = _ffmpeg_exe()
    if exe is None:
        return None
    key = hashlib.md5(f"{path}{os.path.getmtime(path)}".encode()).hexdigest()[:10]
    out = os.path.join(tempfile.gettempdir(), f"umlc_h264_{key}.mp4")
    if not os.path.exists(out):
        cmd = [exe, "-v", "error", "-y", "-i", path, "-vf", "scale='min(960,iw)':-2",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-an", out]
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            return None
    return out if _can_read_video(out) else None


# --------------------------------------------------------------------------- #
# Sidebar: crossing context
# --------------------------------------------------------------------------- #
hist_df = load_hist_df()
hist_model = load_hist_model()

with st.sidebar:
    st.title("🚆 UMLC Risk (RAAF)")
    st.caption("Risk-Aware Attention Fusion for predictive level-crossing safety")
    st.subheader("Crossing context")
    crossing_id = st.selectbox("Crossing", sorted(hist_df["crossing_id"].unique()))
    day_idx = st.selectbox("Day of week", range(7), format_func=lambda i: DAYS[i])
    hour = st.slider("Hour of day", 0, 23, 17)
    barrier_down = st.checkbox(
        "Barrier down", value=True,
        help="Manually supplied. The prototype does NOT detect barrier state from video.",
    )
    st.caption("Barrier state is a manual input in this prototype (not auto-detected).")

    hist_feats = hist_model.get_risk_features(crossing_id, hour, day_idx)
    hist_vec = historical_to_feature_vector(hist_feats)
    with st.expander("Historical features for this context", expanded=False):
        st.dataframe(pd.DataFrame({"feature": HIST_FEATURE_NAMES, "value": hist_vec.round(3)}),
                     hide_index=True)
        st.caption("Nearest hour bucket in the (synthetic) historical CSV is used.")

    st.divider()
    st.caption("Alert tiers are project-defined thresholds, not railway safety standards.")
    for lo, hi, tier in ALERT_TIERS:
        st.markdown(f"<span style='color:{TIER_COLORS[tier]}'>●</span> **{tier}** "
                    f"{lo:.2f} – {min(hi, 1.0):.2f}", unsafe_allow_html=True)

st.warning(
    "**Prototype.** RAAF is trained on *synthetic* risk labels and has not been validated "
    "against real accident or near-miss outcomes. Scores are not calibrated accident probabilities.",
    icon="⚠️",
)

tab_over, tab_sim, tab_vid, tab_hist, tab_eval, tab_lim = st.tabs(
    ["Overview", "Scenario Simulator", "Video Analysis", "Historical Risk", "Evaluation", "Limitations"]
)

# --------------------------------------------------------------------------- #
# Tab 1: Overview
# --------------------------------------------------------------------------- #
with tab_over:
    st.header("Risk-Aware Attention Fusion for Predictive Railway Level Crossing Safety")
    st.markdown(
        "The system estimates risk at unmanned level crossings by fusing **what the camera sees now** "
        "with **what historical data says about the crossing**, and maps the result to one of four alert tiers."
    )
    st.code(
        "Video frame ──► YOLOv8 (people / vehicles) ──► 5-dim detection vector ─┐\n"
        "                                                                        ├─► RAAF ─► risk 0–1 ─► NONE / ADVISORY / WARNING / CRITICAL\n"
        "Historical data (crossing, hour, day) ──► 4-dim historical vector ─────┘\n"
        "                                          (softmax attention over the 2 streams)",
        language="text",
    )
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Detection vector (5)")
        st.markdown("- people count (clipped at 10, normalised)\n- vehicle count (clipped at 5, normalised)\n"
                    "- small-object fraction\n- minimum detection confidence\n- barrier-down flag (manual)")
    with c2:
        st.subheader("Historical vector (4)")
        st.markdown("- base risk score\n- incident count (normalised)\n- daily footfall (normalised)\n"
                    "- train frequency per hour (normalised)")

    st.subheader("Component status")
    st.dataframe(pd.DataFrame([
        ["YOLOv8 inference", "Implemented", "Pretrained COCO weights; not retrained on crossing footage"],
        ["Detection feature extraction", "Implemented", "5-dim vector"],
        ["Historical risk (CSV lookup)", "Implemented", "CSV is synthetic placeholder data"],
        ["Published logistic regression", "Implemented", "Chhotu & Suman (2023) — severity model, shown in Historical Risk tab"],
        ["RAAF fusion model", "Implemented", "Trained on synthetic labels"],
        ["Four-tier mapping", "Implemented", "Project-defined thresholds"],
        ["Real accident-outcome validation", "Not done", "Future work"],
        ["Automatic barrier detection", "Not done", "Manual input"],
        ["Live train-arrival prediction", "Not done", "Only historical train frequency is used"],
        ["Automatic retraining", "Not done", "—"],
    ], columns=["Component", "Status", "Note"]), hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 2: Scenario simulator
# --------------------------------------------------------------------------- #
PRESETS = {
    "Empty crossing, barrier down": [0.0, 0.0, 0.0, 0.0, 1.0],
    "Pedestrian clearly visible, barrier UP": [0.3, 0.0, 0.0, 0.9, 0.0],
    "Pedestrian clearly visible, barrier DOWN": [0.3, 0.0, 0.0, 0.9, 1.0],
    "Partially occluded pedestrian, barrier DOWN": [0.2, 0.1, 0.7, 0.35, 1.0],
    "Stalled vehicle on tracks, barrier DOWN": [0.0, 0.6, 0.0, 0.85, 1.0],
    "Custom (sliders)": None,
}

with tab_sim:
    st.header("Scenario Simulator")
    st.caption("Feeds hand-crafted detection vectors through the trained RAAF model. "
               "Historical features come from the crossing / hour / day chosen in the sidebar.")
    fusion = load_fusion()

    choice = st.selectbox("Scenario", list(PRESETS.keys()))
    if PRESETS[choice] is None:
        s1, s2 = st.columns(2)
        with s1:
            people = st.slider("People (normalised)", 0.0, 1.0, 0.3, 0.05)
            vehicles = st.slider("Vehicles (normalised)", 0.0, 1.0, 0.0, 0.05)
            small = st.slider("Small-object fraction", 0.0, 1.0, 0.0, 0.05)
        with s2:
            minconf = st.slider("Min detection confidence", 0.0, 1.0, 0.9, 0.05)
            st.markdown(f"Barrier down (from sidebar): **{barrier_down}**")
        det_vec = np.array([people, vehicles, small, minconf, 1.0 if barrier_down else 0.0], dtype=np.float32)
    else:
        det_vec = np.array(PRESETS[choice], dtype=np.float32)

    risk, (w_det, w_hist) = fusion.predict(det_vec, hist_vec)
    show_assessment(risk, w_det, w_hist)
    st.caption("Attention weights show how the model splits contribution between the two streams. "
               "They do not prove that a feature caused the risk.")

    st.subheader("Comparison with baselines")
    base_det = detection_only_risk(det_vec)
    base_naive = naive_fusion_risk(det_vec, hist_vec)
    comp = pd.DataFrame({
        "Model": ["Detection-only", "Naive fusion (50/50)", "RAAF (trained)"],
        "Risk score": [base_det, base_naive, risk],
        "Tier": [risk_to_alert_tier(base_det), risk_to_alert_tier(base_naive), risk_to_alert_tier(risk)],
    })
    cc1, cc2 = st.columns([1, 1])
    cc1.dataframe(comp.style.format({"Risk score": "{:.3f}"}), hide_index=True)
    cc2.bar_chart(comp.set_index("Model")["Risk score"])

    with st.expander("Feature vectors fed to the model"):
        v1, v2 = st.columns(2)
        v1.dataframe(pd.DataFrame({"detection feature": DET_FEATURE_NAMES, "value": det_vec.round(3)}),
                     hide_index=True)
        v2.dataframe(pd.DataFrame({"historical feature": HIST_FEATURE_NAMES, "value": hist_vec.round(3)}),
                     hide_index=True)

    with st.expander("All five preset scenarios at once"):
        rows = []
        for name, vec in PRESETS.items():
            if vec is None:
                continue
            d = np.array(vec, dtype=np.float32)
            r, (wd, wh) = fusion.predict(d, hist_vec)
            rows.append([name, r, risk_to_alert_tier(r), wd, wh])
        st.dataframe(pd.DataFrame(rows, columns=["Scenario", "Risk", "Tier", "w_detection", "w_history"])
                     .style.format({"Risk": "{:.3f}", "w_detection": "{:.2f}", "w_history": "{:.2f}"}),
                     hide_index=True)

    with st.expander("Sensitivity sweep: how risk and attention change with one feature"):
        sweep_idx = st.selectbox("Feature to sweep", range(4), format_func=lambda i: DET_FEATURE_NAMES[i])
        xs = np.linspace(0, 1, 51, dtype=np.float32)
        sweep = np.tile(det_vec, (len(xs), 1))
        sweep[:, sweep_idx] = xs
        with torch.no_grad():
            r_t, a_t = fusion(torch.tensor(sweep),
                              torch.tensor(np.tile(hist_vec, (len(xs), 1)), dtype=torch.float32))
        sweep_df = pd.DataFrame({
            DET_FEATURE_NAMES[sweep_idx]: xs,
            "risk": r_t.squeeze(-1).numpy(),
            "w_detection": a_t[:, 0].numpy(),
        }).set_index(DET_FEATURE_NAMES[sweep_idx])
        st.line_chart(sweep_df)
        st.caption("Other inputs held at the values of the scenario selected above.")

# --------------------------------------------------------------------------- #
# Tab 3: Video analysis
# --------------------------------------------------------------------------- #
with tab_vid:
    st.header("Video Analysis (real YOLOv8 detection)")
    st.caption("Pretrained YOLOv8n (COCO) detects people and vehicles; features are fused with the "
               "historical context from the sidebar. CPU inference with test-time augmentation is slow — "
               "lower the frame cap for a quick run.")

    sources = ["Upload a video"]
    if SAMPLE_VIDEO.exists():
        sources.insert(0, f"Bundled sample ({SAMPLE_VIDEO.name})")
    src_choice = st.radio("Video source", sources, horizontal=True)
    uploaded = None
    if src_choice == "Upload a video":
        uploaded = st.file_uploader("Crossing footage", type=["mp4", "avi", "mov", "mkv", "webm"])

    o1, o2, o3, o4 = st.columns(4)
    sample_every = o1.slider("Analyse every Nth frame", 1, 60, 5)
    max_frames = o2.slider("Max frames to analyse", 5, 500, 40, step=5)
    imgsz = o3.selectbox("Inference size", [480, 640, 960], index=1)
    use_tta = o4.checkbox("Test-time augmentation", value=False,
                          help="Better small/occluded recall, but several times slower.")
    conf_thr = st.slider("Detection confidence threshold", 0.05, 0.90, 0.25, 0.05)

    run = st.button("▶ Analyse video", type="primary")

    if run:
        import cv2

        video_path = None
        if src_choice.startswith("Bundled"):
            video_path = str(SAMPLE_VIDEO)
        elif uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".mp4"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded.read())
            tmp.close()
            video_path = tmp.name

        if video_path is not None:
            with st.spinner("Checking video codec (converting to H.264 if needed)..."):
                video_path = ensure_readable_video(video_path)
            if video_path is None:  # unreadable and no ffmpeg available
                st.error("OpenCV cannot decode this video (likely AV1/HEVC) and ffmpeg was not found. "
                         "Install ffmpeg or `pip install imageio-ffmpeg`, or re-encode the clip to H.264 .mp4.")
                video_path = ""  # sentinel: error already shown

        if video_path is None:
            st.error("Please upload a video first.")
        elif video_path == "":
            pass
        else:
            pipe = load_pipeline()
            pipe.detector.imgsz = int(imgsz)
            pipe.detector.use_augmentation = bool(use_tta)
            pipe.detector.conf_threshold = float(conf_thr)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                st.error("Could not open this video. Try an .mp4 (H.264) file.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                target = min(max_frames, math.ceil(total / sample_every)) if total > 0 else max_frames

                prog = st.progress(0.0, text="Starting...")
                frame_slot = st.empty()
                metric_slot = st.empty()

                rows, best = [], {"risk": -1.0, "img": None, "idx": 0}
                idx = 0
                while len(rows) < max_frames:
                    if not cap.grab():
                        break
                    if idx % sample_every == 0:
                        ok, frame = cap.retrieve()
                        if ok:
                            det = pipe.detector.detect(frame, frame_index=idx)
                            det_vec_v = detection_to_feature_vector(det, barrier_down)
                            r, (wd, wh) = pipe.fusion.predict(det_vec_v, hist_vec)
                            tier = risk_to_alert_tier(r)
                            rows.append({
                                "frame": idx, "time_s": idx / fps, "risk_score": r, "alert_tier": tier,
                                "w_detection": wd, "w_history": wh,
                                "people_count": det.people_count, "vehicle_count": det.vehicle_count,
                                "min_confidence": det.min_confidence,
                            })
                            annotated = draw_boxes(frame, det.boxes)
                            if r > best["risk"]:
                                best = {"risk": r, "img": annotated, "idx": idx}
                            frame_slot.image(annotated, caption=f"Frame {idx}  |  risk {r:.2f}  |  {tier}")
                            metric_slot.markdown(
                                f"{tier_badge(tier)} &nbsp; people **{det.people_count}** · "
                                f"vehicles **{det.vehicle_count}** · w_det **{wd:.2f}** · w_hist **{wh:.2f}**",
                                unsafe_allow_html=True)
                            prog.progress(min(len(rows) / max(target, 1), 1.0),
                                          text=f"Analysed {len(rows)}/{target} sampled frames")
                    idx += 1
                cap.release()
                prog.empty()

                if rows:
                    st.session_state["video_results"] = {
                        "df": pd.DataFrame(rows), "best": best,
                        "meta": f"{crossing_id}, {DAYS[day_idx]} {hour:02d}:00, barrier "
                                f"{'down' if barrier_down else 'up'}, every {sample_every} frames, "
                                f"imgsz {imgsz}, TTA {'on' if use_tta else 'off'}",
                    }
                else:
                    st.error("No frames could be read from this video.")

    res = st.session_state.get("video_results")
    if res:
        df = res["df"]
        st.divider()
        st.subheader("Results")
        st.caption(res["meta"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frames analysed", len(df))
        m2.metric("Peak risk", f"{df['risk_score'].max():.3f}")
        m3.metric("Mean risk", f"{df['risk_score'].mean():.3f}")
        m4.metric("Max people in a frame", int(df["people_count"].max()))

        plot_timeline(df)

        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Frames per alert tier**")
            counts = df["alert_tier"].value_counts().reindex(TIER_ORDER, fill_value=0)
            st.bar_chart(counts)
        with right:
            if res["best"]["img"] is not None:
                st.markdown(f"**Highest-risk frame** (frame {res['best']['idx']}, "
                            f"risk {res['best']['risk']:.2f})")
                st.image(res["best"]["img"])

        st.markdown("**Mean attention weights over the video:** "
                    f"detection {df['w_detection'].mean():.2f} · history {df['w_history'].mean():.2f}")
        st.dataframe(df.style.format({"time_s": "{:.1f}", "risk_score": "{:.3f}", "w_detection": "{:.3f}",
                                      "w_history": "{:.3f}", "min_confidence": "{:.2f}"}), hide_index=True)
        st.download_button("⬇ Download risk log (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="risk_log.csv", mime="text/csv")

# --------------------------------------------------------------------------- #
# Tab 4: Historical risk
# --------------------------------------------------------------------------- #
with tab_hist:
    st.header("Historical Risk")
    st.subheader("Historical CSV (synthetic placeholder data)")
    st.dataframe(hist_df, hide_index=True)
    st.bar_chart(hist_df.pivot_table(index="hour_of_day", columns="crossing_id",
                                     values="base_risk_score", aggfunc="mean"))

    st.subheader("Published logistic regression — Chhotu & Suman (2023)")
    st.caption("Infrastructures 8(6), 101 · P(accident is FATAL | an accident occurs), Northern Railway, "
               "N=225. This is a **severity** model, not an incidence model, so it is shown here as a "
               "standalone calculator and is not wired into the RAAF input vector.")

    only_sig = st.checkbox("Use only statistically significant predictors (p < 0.05)", value=True)
    a, b, c = st.columns(3)
    with a:
        is_urban = st.checkbox("Urban (vs rural)", False)
        is_double = st.checkbox("Double track", False)
        is_night = st.checkbox("Night", False)
        is_wet = st.checkbox("Wet weather", False)
        is_unmanned = st.checkbox("Unmanned crossing", True)
    with b:
        is_earthen = st.checkbox("Earthen road surface", False)
        is_goods = st.checkbox("Goods train", False)
        is_heavy = st.checkbox("Heavy vehicle", False)
        is_straight = st.checkbox("Straight geometry", True)
        warning_ok = st.checkbox("Warning device installed properly", False)
    with c:
        is_weekday = st.checkbox("Weekday", True)
        is_peak = st.checkbox("Peak hour", False)
        is_broad = st.checkbox("Broad gauge", True)
        driver_fault = st.checkbox("Driver at fault", True)
        speed = st.slider("Average train speed (km/h)", 10, 130, 60)

    cond = RealCrossingConditions(
        is_urban=is_urban, is_double_track=is_double, is_night=is_night, is_wet_weather=is_wet,
        is_unmanned=is_unmanned, is_earthen_surface=is_earthen, train_speed_kmh=float(speed),
        is_goods_train=is_goods, is_heavy_vehicle=is_heavy, is_straight_geometry=is_straight,
        warning_device_installed=warning_ok, is_weekday=is_weekday, is_peak_hour=is_peak,
        is_broad_gauge=is_broad, driver_at_fault=driver_fault,
    )

    # Same computation as predict_fatality_probability, but keeping per-term contributions visible.
    terms = [("intercept", 1.0, *COEFFICIENTS["intercept"])]
    for field_name, key in FIELD_TO_COEFF_KEY.items():
        terms.append((key, 1.0 if getattr(cond, field_name) else 0.0, *COEFFICIENTS[key]))
    terms.append(("avg_speed_kmh", float(speed), *COEFFICIENTS["avg_speed_kmh"]))

    rows, z = [], 0.0
    for name, val, est, p, sig in terms:
        used = sig or not only_sig or name == "intercept"
        contrib = est * val if used else 0.0
        z += contrib
        rows.append([name, val, est, p, "yes" if sig else "no", contrib if used else None])
    prob = 1.0 / (1.0 + math.exp(-z))

    r1, r2 = st.columns([1, 2])
    r1.metric("P(fatal | accident)", f"{prob:.3f}")
    r1.caption(f"z = {z:.2f}.  This is not the probability that an accident occurs.")
    r2.dataframe(pd.DataFrame(rows, columns=["term", "value", "coefficient", "p-value", "significant",
                                              "contribution to z"])
                 .style.format({"coefficient": "{:.3f}", "p-value": "{:.3f}", "contribution to z": "{:.2f}"},
                               na_rep="skipped"), hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 5: Evaluation
# --------------------------------------------------------------------------- #
with tab_eval:
    st.header("Comparative Evaluation (synthetic benchmark)")
    st.caption("Detection-only vs. naive 50/50 fusion vs. RAAF on held-out synthetic samples. "
               "The ground truth is generated by a hand-written risk function, so this shows that the "
               "fusion learns the intended patterns — not that it predicts real accidents.")
    e1, e2 = st.columns(2)
    n_train = e1.slider("Training samples", 500, 5000, 3000, step=500)
    n_test = e2.slider("Test samples", 200, 3000, 1000, step=200)

    if st.button("Run benchmark"):
        st.session_state["bench"] = run_benchmark(n_train, n_test)
        st.session_state["bench_cfg"] = (n_train, n_test)

    bench = st.session_state.get("bench")
    if bench is not None:
        ntr, nte = st.session_state["bench_cfg"]
        st.caption(f"Results for {ntr} training / {nte} test samples (lower MAE and higher other metrics are better).")
        st.dataframe(bench.style.format("{:.4f}"))
        g1, g2 = st.columns(2)
        g1.markdown("**MAE vs. continuous ground truth**")
        g1.bar_chart(bench[["MAE (continuous risk)"]])
        g2.markdown("**Classification metrics (risk ≥ 0.5)**")
        g2.bar_chart(bench[["Accuracy", "Precision", "Recall", "F1"]])

# --------------------------------------------------------------------------- #
# Tab 6: Limitations
# --------------------------------------------------------------------------- #
with tab_lim:
    st.header("Limitations and honest claims")
    st.markdown(
        """
- **Synthetic labels.** RAAF is trained against a hand-written risk function; no real accident or near-miss outcomes were used.
- **Synthetic history.** `historical_risk_data.csv` is placeholder data. The published logistic regression is real but models fatality *severity*, not accident frequency.
- **Pretrained detector.** YOLOv8n uses COCO weights and has not been fine-tuned on railway-crossing footage. Test-time augmentation and a lower threshold help recall but do not replace retraining.
- **Barrier state is manual.** It is not detected from the video.
- **No train-arrival information.** Only average historical train frequency per hour is used, not when the next train arrives.
- **Not Transformer attention.** RAAF is a two-branch softmax weighting; attention weights show relative stream contribution, not causation.
- **Thresholds are project-defined** (0.30 / 0.55 / 0.75), not railway standards, and the score is not a calibrated probability.
- **No retraining loop and no hardware control.** The app displays alerts only; it does not operate barriers or signals.

**Next steps:** annotated crossing footage, validation against real incident / near-miss data, live train-arrival data, automatic barrier detection, and edge-deployment tests.
"""
    )
