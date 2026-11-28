"""Simpang: road perception for Indonesian traffic (YOLOv8s + ByteTrack on BDD100K)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

from simpang.annotate import annotate
from simpang.constants import PALETTE, VEHICLE_CLASSES, hex_color
from simpang.counting import class_breakdown, survey_table
from simpang.inference import detect
from simpang.video import analyze_video

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "models" / "best.pt"
ASSETS = ROOT / "assets"
SAMPLE_DIR = ASSETS / "samples"
REPO_URL = "https://github.com/mhdridwannst/Image-Processing-BDDK100"

APP_NAME = "OneTraffic"
TAGLINE = "Road perception for Indonesian traffic"

PRESETS = {
    "Balanced": {"conf": 0.35, "iou": 0.50, "imgsz": 640},
    "Crowded scene": {"conf": 0.25, "iou": 0.60, "imgsz": 960},
    "Strict": {"conf": 0.50, "iou": 0.45, "imgsz": 640},
}

st.set_page_config(page_title="Simpang | Road perception", layout="wide", initial_sidebar_state="expanded")

# Visual identity: concrete background, asphalt ink, lane-marking yellow.
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp button {
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, [data-testid="stMetricValue"] {
    font-family: 'Barlow Condensed', 'IBM Plex Sans', sans-serif;
    font-weight: 600;
}
.stApp h1 { font-size: 3.4rem; line-height: 1.0; margin-bottom: .35rem; padding-bottom: 0; }
.stApp h2, .stApp h3 { letter-spacing: .01em; }
.block-container { padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1360px; }

.lane { border-top: 4px dashed #F2B705; margin: .9rem 0 1.4rem; }
.lede { font-size: 1.08rem; max-width: 66ch; color: #3A444B; margin: 0; }

[data-testid="stMetricValue"] { font-size: 2.4rem; }
[data-testid="stMetricLabel"] p { font-size: .92rem; color: #56616A; }

div[data-baseweb="tab-highlight"] { background-color: transparent !important; }
button[data-baseweb="tab"][aria-selected="true"] { box-shadow: inset 0 -4px 0 #F2B705; }
button[data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 500; }

[data-testid="stSidebar"] h3 { font-size: 1.5rem; margin-bottom: .2rem; }
</style>
""",
    unsafe_allow_html=True,
)

if not WEIGHTS.exists():
    st.error(f"Model weights not found at `{WEIGHTS.relative_to(ROOT)}`.")
    st.stop()


@st.cache_resource(show_spinner="Loading model...")
def load_model() -> YOLO:
    return YOLO(str(WEIGHTS))


model = load_model()
NAMES: dict[int, str] = model.names
NAME_TO_ID = {n: i for i, n in NAMES.items()}


def show_image(target, img, **kwargs) -> None:
    """Full-width image that works on old and new Streamlit versions."""
    try:
        target.image(img, width="stretch", **kwargs)
    except Exception:
        target.image(img, use_container_width=True, **kwargs)


def class_chart(df: pd.DataFrame, value: str):
    domain = list(PALETTE)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=2, size=16)
        .encode(
            x=alt.X(f"{value}:Q", title=None, axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Class:N", sort="-x", title=None),
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(domain=domain, range=[hex_color(PALETTE[c]) for c in domain]),
                legend=None,
            ),
            tooltip=["Class", value],
        )
        .properties(height=max(60, 28 * len(df) + 12))
    )


# ---------------------------------------------------------------------------
# Sidebar: settings shared by photo and video
# ---------------------------------------------------------------------------
st.session_state.setdefault("preset", "Balanced")
for _k, _v in PRESETS["Balanced"].items():
    st.session_state.setdefault(_k, _v)


def apply_preset() -> None:
    chosen = st.session_state.get("preset")
    if chosen:
        st.session_state.update(PRESETS[chosen])


def clear_preset() -> None:
    st.session_state["preset"] = None


with st.sidebar:
    st.subheader("Detection")
    st.segmented_control(
        "Preset", list(PRESETS), key="preset", on_change=apply_preset,
        help="Crowded scene lowers the threshold, keeps overlapping boxes and uses a larger input. "
             "It suits dense motorbike traffic and is slower.",
    )
    st.slider(
        "Confidence threshold", 0.05, 0.90, step=0.05, key="conf", on_change=clear_preset,
        help="Lower values find more objects but add false positives. Below 0.25 expect noise.",
    )
    st.slider(
        "Overlap threshold (NMS IoU)", 0.30, 0.90, step=0.05, key="iou", on_change=clear_preset,
        help="Higher values keep more overlapping boxes, which helps when vehicles are packed together.",
    )
    st.segmented_control(
        "Input size", [640, 960, 1280], key="imgsz", on_change=clear_preset,
        help="Larger input helps small and distant objects, but is slower on CPU.",
    )
    with st.expander("Classes"):
        picked = st.multiselect(
            "Classes", list(NAMES.values()), default=list(NAMES.values()), label_visibility="collapsed"
        )
    show_labels = st.toggle("Show labels", value=True)

    st.divider()
    st.caption("YOLOv8s fine-tuned on BDD100K. Tracking by ByteTrack. Source code under AGPL-3.0.")
    st.link_button("View source on GitHub", REPO_URL)

conf = st.session_state["conf"]
iou = st.session_state["iou"]
imgsz = st.session_state.get("imgsz") or 640
class_ids = None if len(picked) == len(NAMES) else [NAME_TO_ID[n] for n in picked]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title(APP_NAME)
st.markdown(
    f'<p class="lede"><strong>{TAGLINE}.</strong> Detect cars, motorbikes, people and signs in a street '
    "photo, or count vehicles crossing a line in a video. YOLOv8s fine-tuned on BDD100K, tracked with ByteTrack.</p>"
    '<div class="lane"></div>',
    unsafe_allow_html=True,
)

tab_photo, tab_video, tab_model = st.tabs(["Photo", "Video count", "Model"])

# ---------------------------------------------------------------------------
# Photo
# ---------------------------------------------------------------------------
with tab_photo:
    upload = st.file_uploader("Street or dashcam photo", type=["jpg", "jpeg", "png"])

    samples = {}
    if SAMPLE_DIR.exists():
        samples = {
            p.stem.replace("_", " "): p
            for p in sorted(SAMPLE_DIR.iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
    sample_choice = (
        st.segmented_control("Or try a sample", list(samples), default=next(iter(samples))) if samples else None
    )

    image = None
    if upload is not None:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    elif sample_choice:
        image = Image.open(samples[sample_choice]).convert("RGB")

    if image is None:
        st.caption("Upload a photo to start. Detection runs as soon as the file is loaded.")
    elif not picked:
        st.warning("Select at least one class in the sidebar.")
    else:
        image.thumbnail((2560, 2560))
        rgb = np.array(image)
        det = detect(model, rgb, conf, iou, imgsz, class_ids)
        st.session_state["last_ms"] = det.latency_ms

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Objects", len(det))
        m2.metric("Classes", len(set(det.cls_ids.tolist())))
        m3.metric("Mean confidence", f"{det.confs.mean() * 100:.0f}%" if len(det) else "n/a")
        m4.metric("Latency on this server", f"{det.latency_ms:.0f} ms")

        if len(det) == 0:
            st.info("Nothing found at this threshold. Lower the confidence or try the Crowded scene preset.")
            show_image(st, rgb)
        else:
            annotated = annotate(rgb, det.boxes, det.cls_ids, NAMES, confs=det.confs, labels=show_labels)
            view = st.segmented_control(
                "View", ["Detections", "Original"], default="Detections", label_visibility="collapsed"
            )
            show_image(st, rgb if view == "Original" else annotated)

            table = pd.DataFrame({"Class": [NAMES[int(c)] for c in det.cls_ids], "Confidence": det.confs})
            summary = (
                table.groupby("Class")
                .agg(Count=("Class", "size"), Confidence=("Confidence", "mean"))
                .reset_index()
                .sort_values("Count", ascending=False)
            )

            st.subheader("What was found")
            left, right = st.columns([3, 2], gap="large")
            left.altair_chart(class_chart(summary, "Count"))
            right.dataframe(
                summary,
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Mean confidence", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )

            csv = pd.DataFrame(
                {
                    "class": [NAMES[int(c)] for c in det.cls_ids],
                    "confidence": det.confs.round(4),
                    "x1": det.boxes[:, 0].round(1), "y1": det.boxes[:, 1].round(1),
                    "x2": det.boxes[:, 2].round(1), "y2": det.boxes[:, 3].round(1),
                }
            ).to_csv(index=False)
            buf = io.BytesIO()
            Image.fromarray(annotated).save(buf, format="PNG")
            d1, d2, _ = st.columns([1, 1, 2])
            d1.download_button("Download image", buf.getvalue(), "detections.png", "image/png")
            d2.download_button("Download detections (CSV)", csv, "detections.csv", "text/csv")

# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------
with tab_video:
    vid = st.file_uploader("Street or dashcam footage", type=["mp4", "mov", "avi", "mkv"])

    c1, c2, c3, c4 = st.columns(4)
    orientation = c1.radio(
        "Counting line", ["Vertical", "Horizontal"], horizontal=True,
        help="A vertical line counts traffic moving left or right across the frame. "
             "A horizontal line counts traffic moving towards or away from the camera.",
    )
    line_pos = c2.slider("Line position", 0.10, 0.90, 0.50, 0.05)
    stride = c3.select_slider(
        "Process every Nth frame", options=[1, 2, 3], value=1,
        help="2 or 3 is faster, but fast objects may lose their track.",
    )
    max_frames = c4.select_slider("Frames to process", options=[150, 300, 600], value=300)

    count_people = st.checkbox("Also count pedestrians", value=False)
    allowed = set(VEHICLE_CLASSES) | ({"person"} if count_people else set())
    vid_class_ids = [NAME_TO_ID[n] for n in picked if n in allowed]
    run = st.button("Analyze video", type="primary", disabled=vid is None)

    if run and vid is not None:
        if not vid_class_ids:
            st.warning("Select at least one vehicle class in the sidebar (car, bus, truck, motor, bike).")
        else:
            preview = st.empty()
            bar = st.progress(0.0, text="Starting...")

            def on_frame(done: int, target: int, frame_rgb: np.ndarray) -> None:
                show_image(preview, frame_rgb)
                bar.progress(min(1.0, done / target), text=f"Frame {done} of {target}")

            try:
                outcome = analyze_video(
                    vid.getvalue(), Path(vid.name).suffix or ".mp4", str(WEIGHTS),
                    conf=conf, iou=iou, imgsz=imgsz, class_ids=vid_class_ids,
                    vertical=orientation == "Vertical", line_pos=line_pos,
                    stride=stride, max_frames=max_frames, labels=show_labels,
                    on_frame=on_frame,
                    on_encode=lambda: bar.progress(1.0, text="Encoding video..."),
                )
                st.session_state["video_result"] = {"outcome": outcome, "source": (vid.name, vid.size)}
            except Exception as exc:  # noqa: BLE001
                st.error(f"Analysis failed: {exc}")
            finally:
                preview.empty()
                bar.empty()

    stored = st.session_state.get("video_result")
    if stored and vid is not None and stored["source"] == (vid.name, vid.size):
        outcome = stored["outcome"]
        ev: pd.DataFrame = outcome.events
        dir_a, dir_b = outcome.dirs

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Crossed the line", len(ev))
        m2.metric(dir_a, int((ev["direction"] == dir_a).sum()))
        m3.metric(dir_b, int((ev["direction"] == dir_b).sum()))
        m4.metric("Frames analyzed", outcome.frames)

        left, right = st.columns([3, 2], gap="large")
        left.video(outcome.video)
        with right:
            if len(ev):
                st.dataframe(survey_table(ev, dir_a, dir_b, outcome.duration_s))
                st.caption(
                    f"Per-hour figures extrapolate the {outcome.duration_s:.0f} s that were analyzed, so treat "
                    "them as rough estimates, not as a replacement for a manual traffic count."
                )
                with st.expander("Breakdown by class"):
                    st.dataframe(class_breakdown(ev, dir_a, dir_b))
            else:
                st.info("Nothing crossed the line. Move the line to where traffic passes, or lower the confidence.")
            st.download_button("Download video", outcome.video, "tracked.mp4", "video/mp4")
            st.download_button("Download crossing log (CSV)", ev.to_csv(index=False), "crossings.csv", "text/csv")
    elif (ASSETS / "traffic_analytics_demo.gif").exists():
        st.caption("Example output")
        show_image(st, str(ASSETS / "traffic_analytics_demo.gif"))

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
PIPELINE = """
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.35;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
        color="#262D33", fillcolor="#F8F9F9", fontcolor="#1E2429", margin="0.15,0.08"];
  edge [color="#56616A", arrowsize=0.7];
  frame [label="Photo or\\nvideo frame"];
  yolo [label="YOLOv8s\\n10 BDD100K classes"];
  filt [label="Confidence and\\nNMS filter"];
  track [label="ByteTrack\\nvehicle IDs"];
  line [label="Line crossing\\n(once per ID)", fillcolor="#F2B705", color="#262D33"];
  survey [label="Survey summary\\nMC / LV / HV / UM"];
  frame -> yolo -> filt -> track -> line -> survey;
}
"""

with tab_model:
    metrics = {"map50": 0.444, "precision_car": 0.743, "gpu_ms": 2.5, "gpu": "Tesla T4"}
    metrics_file = ASSETS / "metrics.json"
    if metrics_file.exists():
        try:
            metrics.update(json.loads(metrics_file.read_text()))
        except Exception:  # noqa: BLE001
            pass

    st.subheader("How it works")
    st.graphviz_chart(PIPELINE)

    st.subheader("Validation results")
    cards = [("mAP@50", f"{metrics['map50'] * 100:.1f}%")]
    if metrics.get("map50_95") is not None:
        cards.append(("mAP@50-95", f"{metrics['map50_95'] * 100:.1f}%"))
    if "precision_car" in metrics and not metrics_file.exists():
        cards.append(("Car precision", f"{metrics['precision_car'] * 100:.1f}%"))
    cards.append((f"Speed on {metrics['gpu']}", f"{metrics['gpu_ms']} ms"))
    last_ms = st.session_state.get("last_ms")
    cards.append(("Speed on this server (CPU)", f"{last_ms:.0f} ms" if last_ms else "run a photo first"))
    for col, (label, value) in zip(st.columns(len(cards)), cards):
        col.metric(label, value)

    per_class = metrics.get("per_class")
    if per_class:
        st.subheader("Accuracy by class")
        pc = pd.DataFrame(
            [{"Class": k, "AP@50": v["ap50"], "AP@50-95": v["ap50_95"]} for k, v in per_class.items()]
        ).sort_values("AP@50", ascending=False)
        st.dataframe(
            pc,
            hide_index=True,
            column_config={
                c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f")
                for c in ("AP@50", "AP@50-95")
            },
        )

    if (ASSETS / "portfolio_evaluation.png").exists():
        st.subheader("Training curves and confusion matrix")
        show_image(st, str(ASSETS / "portfolio_evaluation.png"))

    st.subheader("Known limits")
    st.markdown(
        "- Trained for 15 epochs at 640 px, so small and distant objects are often missed in dense scenes. "
        "The Crowded scene preset and a larger input size help.\n"
        "- BDD100K is dashcam footage from US cities. Heavy motorbike traffic in Southeast Asia is outside "
        "the training distribution, so expect lower confidence there.\n"
        "- Line counting relies on tracker IDs. In heavy occlusion an ID can switch, which causes a miss or a double count."
    )
    st.link_button("Read the model card", f"{REPO_URL}/blob/main/MODEL_CARD.md")
