"""Road Perception: BDD100K, YOLOv8s and ByteTrack demo."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "models" / "best.pt"
ASSETS = ROOT / "assets"
SAMPLE_DIR = ASSETS / "samples"
REPO_URL = "https://github.com/mhdridwannst/Image-Processing-BDDK100"

st.set_page_config(page_title="Road Perception", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Visual identity: concrete background, asphalt ink, lane-marking yellow.
# ---------------------------------------------------------------------------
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
.block-container { padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1280px; }

.lane { border-top: 4px dashed #F2B705; margin: .9rem 0 1.4rem; }
.lede { font-size: 1.08rem; max-width: 62ch; color: #3A444B; margin: 0; }

[data-testid="stMetricValue"] { font-size: 2.4rem; }
[data-testid="stMetricLabel"] p { font-size: .92rem; color: #56616A; }

div[data-baseweb="tab-highlight"] { background-color: #F2B705 !important; height: 3px !important; }
button[data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 500; }

[data-testid="stSidebar"] h3 { font-size: 1.5rem; margin-bottom: .2rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PALETTE = {  # RGB, colour-blind friendly (Okabe-Ito based)
    "car": (0, 114, 178),
    "bus": (204, 121, 167),
    "truck": (230, 159, 0),
    "train": (102, 51, 153),
    "motor": (213, 94, 0),
    "bike": (240, 228, 66),
    "person": (0, 158, 115),
    "rider": (86, 180, 233),
    "traffic light": (199, 36, 61),
    "traffic sign": (107, 114, 120),
}
STATIC_CLASSES = {"traffic light", "traffic sign"}  # never tracked or counted
ROAD_YELLOW = (242, 183, 5)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def hex_color(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
if not WEIGHTS.exists():
    st.error(f"Model weights not found at `{WEIGHTS.relative_to(ROOT)}`.")
    st.stop()


@st.cache_resource(show_spinner="Loading model...")
def load_model() -> YOLO:
    return YOLO(str(WEIGHTS))


model = load_model()
NAMES: dict[int, str] = model.names
NAME_TO_ID = {n: i for i, n in NAMES.items()}


# ---------------------------------------------------------------------------
# Drawing helpers (all operate on RGB arrays)
# ---------------------------------------------------------------------------
def show_image(target, img, **kwargs) -> None:
    """Full-width image that works on old and new Streamlit versions."""
    try:
        target.image(img, width="stretch", **kwargs)
    except Exception:
        target.image(img, use_container_width=True, **kwargs)


def label_color(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    r, g, b = rgb
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 160 else (255, 255, 255)


def annotate(rgb, boxes, cls_ids, confs=None, track_ids=None, labels=True):
    """Thin boxes with small label chips. Scales with image size."""
    out = np.ascontiguousarray(rgb.copy())
    h, w = out.shape[:2]
    s = max(w, h) / 1280
    thick = max(1, int(round(1.6 * s)))
    fscale = float(np.clip(0.42 * s, 0.34, 0.8))
    pad = 2

    for i, (box, cid) in enumerate(zip(boxes, cls_ids)):
        x1, y1, x2, y2 = (int(v) for v in box)
        name = NAMES[int(cid)]
        color = PALETTE.get(name, (160, 160, 160))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        if not labels:
            continue

        parts = []
        if track_ids is not None:
            parts.append(f"#{int(track_ids[i])}")
        parts.append(name)
        if confs is not None:
            parts.append(f"{float(confs[i]):.2f}")
        text = " ".join(parts)

        (tw, th), base = cv2.getTextSize(text, FONT, fscale, 1)
        chip_h = th + base + 2 * pad
        top = y1 - chip_h if y1 - chip_h >= 0 else y1
        cv2.rectangle(out, (x1, top), (x1 + tw + 2 * pad, top + chip_h), color, -1)
        cv2.putText(out, text, (x1 + pad, top + pad + th), FONT, fscale, label_color(color), 1, cv2.LINE_AA)
    return out


def draw_hud(rgb, lines: list[str]) -> None:
    s = max(rgb.shape[:2]) / 1280
    fs = float(np.clip(0.55 * s, 0.45, 1.0))
    pad = int(8 * s) + 2
    sizes = [cv2.getTextSize(t, FONT, fs, 1)[0] for t in lines]
    line_h = max(sz[1] for sz in sizes) + int(8 * s) + 2
    box_w = max(sz[0] for sz in sizes) + 2 * pad
    cv2.rectangle(rgb, (0, 0), (box_w, line_h * len(lines) + pad), (30, 36, 41), -1)
    for i, t in enumerate(lines):
        cv2.putText(rgb, t, (pad, pad + line_h * (i + 1) - int(6 * s)), FONT, fs, (255, 255, 255), 1, cv2.LINE_AA)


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
# Inference
# ---------------------------------------------------------------------------
def detect(rgb, conf, iou, imgsz, class_ids):
    # Ultralytics treats numpy input as BGR, so convert before predicting.
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    t0 = time.perf_counter()
    res = model.predict(bgr, conf=conf, iou=iou, imgsz=imgsz, classes=class_ids, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0), ms
    return (
        res.boxes.xyxy.cpu().numpy(),
        res.boxes.cls.int().cpu().numpy(),
        res.boxes.conf.cpu().numpy(),
        ms,
    )


def to_browser_mp4(src: str, dst: str) -> str:
    """OpenCV writes mp4v, which most browsers will not play. Re-encode to H.264."""
    try:
        import imageio_ffmpeg

        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src,
                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "veryfast", "-crf", "26", "-movflags", "+faststart", dst,
            ],
            check=True,
            capture_output=True,
        )
        return dst
    except Exception:
        return src


def analyze_video(data, suffix, conf, iou, imgsz, class_ids, vertical, line_pos, stride, max_frames, labels):
    # A fresh model instance per run: the tracker keeps state on the model,
    # so sharing the cached one would leak track IDs between videos and users.
    tracker_model = YOLO(str(WEIGHTS))
    dir_a, dir_b = ("Left to right", "Right to left") if vertical else ("Top to bottom", "Bottom to top")

    with tempfile.TemporaryDirectory() as tmp:
        src_path = os.path.join(tmp, "input" + suffix)
        with open(src_path, "wb") as f:
            f.write(data)

        cap = cv2.VideoCapture(src_path)
        if not cap.isOpened():
            raise ValueError("This video could not be opened. Try an .mp4 encoded as H.264.")

        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames * stride
        target = max(1, min(max_frames, -(-total // stride)))

        raw_path = os.path.join(tmp, "raw.mp4")
        writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))

        line_px = int((w if vertical else h) * line_pos)
        last_ref: dict[int, float] = {}
        counted: set[int] = set()
        events: list[dict] = []
        n_a = n_b = processed = read_idx = 0

        preview = st.empty()
        bar = st.progress(0.0, text="Starting...")

        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            read_idx += 1
            if (read_idx - 1) % stride:
                continue

            res = tracker_model.track(
                frame, persist=True, tracker="bytetrack.yaml",
                conf=conf, iou=iou, imgsz=imgsz, classes=class_ids, verbose=False,
            )[0]
            rgb = np.ascontiguousarray(frame[:, :, ::-1])

            if res.boxes is not None and res.boxes.id is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.int().cpu().numpy()
                cls = res.boxes.cls.int().cpu().numpy()

                for box, tid, cid in zip(boxes, ids, cls):
                    x1, y1, x2, y2 = box
                    # Vertical line: horizontal centre. Horizontal line: bottom edge
                    # of the box, which is where the vehicle touches the road.
                    ref = float((x1 + x2) / 2) if vertical else float(y2)
                    prev = last_ref.get(int(tid))
                    last_ref[int(tid)] = ref
                    if prev is None or int(tid) in counted:
                        continue
                    if prev < line_px <= ref:
                        direction, n_a = dir_a, n_a + 1
                    elif prev > line_px >= ref:
                        direction, n_b = dir_b, n_b + 1
                    else:
                        continue
                    counted.add(int(tid))
                    events.append({
                        "frame": read_idx,
                        "time_s": round(read_idx / fps, 2),
                        "track_id": int(tid),
                        "class": NAMES[int(cid)],
                        "direction": direction,
                    })
                rgb = annotate(rgb, boxes, cls, track_ids=ids, labels=labels)

            if vertical:
                cv2.line(rgb, (line_px, 0), (line_px, h), ROAD_YELLOW, max(2, h // 300))
            else:
                cv2.line(rgb, (0, line_px), (w, line_px), ROAD_YELLOW, max(2, h // 300))
            draw_hud(rgb, [f"{dir_a}: {n_a}", f"{dir_b}: {n_b}"])

            writer.write(np.ascontiguousarray(rgb[:, :, ::-1]))
            processed += 1
            if processed % 4 == 0 or processed == 1:
                show_image(preview, rgb)
                bar.progress(min(1.0, processed / target), text=f"Frame {processed} of {target}")

        cap.release()
        writer.release()
        preview.empty()
        bar.progress(1.0, text="Encoding video...")

        final_path = to_browser_mp4(raw_path, os.path.join(tmp, "final.mp4"))
        with open(final_path, "rb") as f:
            video_bytes = f.read()
        bar.empty()

    return {
        "video": video_bytes,
        "events": pd.DataFrame(events, columns=["frame", "time_s", "track_id", "class", "direction"]),
        "frames": processed,
        "dirs": (dir_a, dir_b),
    }


# ---------------------------------------------------------------------------
# Sidebar: settings shared by photo and video
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Detection")
    conf = st.slider(
        "Confidence threshold", 0.05, 0.90, 0.35, 0.05,
        help="Lower values find more objects but add false positives. Below 0.25 expect noise.",
    )
    iou = st.slider(
        "Overlap threshold (NMS IoU)", 0.30, 0.90, 0.50, 0.05,
        help="Lower values merge overlapping boxes more aggressively. Useful in crowded traffic.",
    )
    imgsz = st.select_slider(
        "Input size", options=[640, 960, 1280], value=640,
        help="Larger input helps small and distant objects, but is slower on CPU.",
    )
    picked = st.multiselect("Classes", list(NAMES.values()), default=list(NAMES.values()))
    show_labels = st.toggle("Show labels", value=True)

    st.divider()
    st.caption("YOLOv8s fine-tuned on BDD100K (10 classes, 15 epochs). Tracking by ByteTrack.")
    st.link_button("View source on GitHub", REPO_URL)

class_ids = None if len(picked) == len(NAMES) else [NAME_TO_ID[n] for n in picked]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Road Perception")
st.markdown(
    '<p class="lede">Find cars, motorbikes, people and signs in a street photo, or count vehicles '
    "crossing a line in a video. YOLOv8s fine-tuned on BDD100K, tracked with ByteTrack.</p>"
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
    sample_choice = st.segmented_control("Or try a sample", list(samples), default=None) if samples else None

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
        boxes, cls_ids, confs, ms = detect(rgb, conf, iou, imgsz, class_ids)
        st.session_state["last_ms"] = ms

        n_classes = len(set(cls_ids.tolist()))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Objects", len(boxes))
        m2.metric("Classes", n_classes)
        m3.metric("Mean confidence", f"{confs.mean() * 100:.0f}%" if len(confs) else "n/a")
        m4.metric("Latency on this server", f"{ms:.0f} ms")

        if len(boxes) == 0:
            st.info("Nothing found at this threshold. Lower the confidence in the sidebar.")
            show_image(st, rgb)
        else:
            annotated = annotate(rgb, boxes, cls_ids, confs=confs, labels=show_labels)
            view = st.segmented_control(
                "View", ["Detections", "Original"], default="Detections", label_visibility="collapsed"
            )
            show_image(st, rgb if view == "Original" else annotated)

            det = pd.DataFrame({"Class": [NAMES[int(c)] for c in cls_ids], "Confidence": confs})
            summary = (
                det.groupby("Class")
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
                    "class": [NAMES[int(c)] for c in cls_ids],
                    "confidence": confs.round(4),
                    "x1": boxes[:, 0].round(1), "y1": boxes[:, 1].round(1),
                    "x2": boxes[:, 2].round(1), "y2": boxes[:, 3].round(1),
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

    vid_class_ids = [NAME_TO_ID[n] for n in picked if n not in STATIC_CLASSES]
    run = st.button("Analyze video", type="primary", disabled=vid is None)

    if run and vid is not None:
        if not vid_class_ids:
            st.warning("Select at least one moving class (car, bus, truck, motor, bike, person, rider).")
        else:
            try:
                st.session_state["video_result"] = {
                    **analyze_video(
                        vid.getvalue(), Path(vid.name).suffix or ".mp4", conf, iou, imgsz, vid_class_ids,
                        orientation == "Vertical", line_pos, stride, max_frames, show_labels,
                    ),
                    "source": (vid.name, vid.size),
                }
            except Exception as exc:  # noqa: BLE001
                st.error(f"Analysis failed: {exc}")

    result = st.session_state.get("video_result")
    if result and vid is not None and result["source"] == (vid.name, vid.size):
        ev: pd.DataFrame = result["events"]
        dir_a, dir_b = result["dirs"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Crossed the line", len(ev))
        m2.metric(dir_a, int((ev["direction"] == dir_a).sum()))
        m3.metric(dir_b, int((ev["direction"] == dir_b).sum()))
        m4.metric("Frames analyzed", result["frames"])

        left, right = st.columns([3, 2], gap="large")
        left.video(result["video"])
        with right:
            if len(ev):
                table = pd.crosstab(ev["class"], ev["direction"]).reindex(columns=[dir_a, dir_b], fill_value=0)
                table["Total"] = table.sum(axis=1)
                st.dataframe(table.sort_values("Total", ascending=False))
            else:
                st.info("Nothing crossed the line. Move the line to where traffic passes, or lower the confidence.")
            st.download_button("Download video", result["video"], "tracked.mp4", "video/mp4")
            st.download_button("Download crossing log (CSV)", ev.to_csv(index=False), "crossings.csv", "text/csv")
    elif (ASSETS / "traffic_analytics_demo.gif").exists():
        st.caption("Example output")
        show_image(st, str(ASSETS / "traffic_analytics_demo.gif"))

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
with tab_model:
    metrics = {"map50": 0.444, "precision_car": 0.743, "gpu_ms": 2.5, "gpu": "Tesla T4"}
    metrics_file = ASSETS / "metrics.json"
    if metrics_file.exists():
        try:
            metrics.update(json.loads(metrics_file.read_text()))
        except Exception:
            pass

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
        "A larger input size in the sidebar helps.\n"
        "- BDD100K is dashcam footage from US cities. Heavy motorbike traffic in Southeast Asia is outside "
        "the training distribution, so expect lower confidence there.\n"
        "- Line counting relies on tracker IDs. In heavy occlusion an ID can switch, which causes a miss or a double count."
    )
