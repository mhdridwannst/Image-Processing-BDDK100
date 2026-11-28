import os
import tempfile
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="BDD100K Traffic Perception", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
div[data-testid="stMetric"] {
    background-color: #161B22;
    border: 1px solid #30363D;
    padding: 12px 16px;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

ALL_CLASSES = ["car", "bus", "truck", "train", "motor", "bike", "person", "rider", "traffic light", "traffic sign"]
COLORS = {"car": (0, 230, 118), "motor": (0, 229, 255), "truck": (255, 145, 0), "bus": (213, 0, 249), "person": (255, 234, 0)}

@st.cache_resource
def load_model():
    return YOLO("models/best.pt")

model = load_model()

with st.sidebar:
    st.header("Inference Controls")
    conf_threshold = st.slider("Confidence Threshold", 0.10, 0.90, 0.35, 0.05)
    selected_classes = st.multiselect("Filter Object Classes", ALL_CLASSES, default=ALL_CLASSES)
    st.divider()
    st.header("Video Analytics Settings")
    line_ratio = st.slider("Sensor Line Position (X)", 0.20, 0.80, 0.50, 0.05)
    max_vid_frames = st.select_slider("Max Frames to Process", options=(150, 300, 600), value=300)
    st.divider()
    st.caption("Model: YOLOv8s (BDD100K Fine-Tuned)")
    st.caption("Tracker: ByteTrack Multi-Object Tracker")
    st.markdown("[GitHub Repository](https://github.com)")

st.title("BDD100K Road Perception & Traffic Analytics")
st.markdown("Real-time road object detection and bidirectional traffic flow counter powered by **YOLOv8s** and **ByteTrack**.")

tab_img, tab_vid, tab_bench = st.tabs(["Image Detection", "Video Traffic Analytics", "Model Benchmarks"])

with tab_img:
    col_up, col_demo = st.columns((3, 1))
    with col_up:
        uploaded_img = st.file_uploader("Upload road imagery (.jpg, .png)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    with col_demo:
        use_sample = st.button("Load Sample Image", use_container_width=True)

    active_pil = None
    if uploaded_img is not None:
        active_pil = Image.open(uploaded_img).convert("RGB")
    elif use_sample and os.path.exists("assets/portfolio_predictions.png"):
        active_pil = Image.open("assets/portfolio_predictions.png").convert("RGB")

    if active_pil is not None:
        img_array = np.array(active_pil)
        class_indices = [ALL_CLASSES.index(c) for c in selected_classes] if selected_classes else None

        t0 = time.perf_counter()
        results = model.predict(img_array, conf=conf_threshold, classes=class_indices, verbose=False)
        infer_ms = (time.perf_counter() - t0) * 1000
        res = results[0]
        annotated_rgb = res.plot()

        counts, confs = {}, []
        if res.boxes is not None and len(res.boxes) > 0:
            confs = res.boxes.conf.cpu().numpy().tolist()
            for cls_id in res.boxes.cls.int().cpu().numpy():
                name = model.names[cls_id]
                counts[name] = counts.get(name, 0) + 1

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Objects Detected", sum(counts.values()))
        k2.metric("Unique Categories", len(counts))
        k3.metric("Mean Confidence", f"{(np.mean(confs) * 100) if confs else 0.0:.1f}%")
        k4.metric("Inference Latency", f"{infer_ms:.1f} ms")

        c1, c2 = st.columns(2)
        c1.image(active_pil, caption="Input Frame", use_container_width=True)
        c2.image(annotated_rgb, caption="YOLOv8s Perception Output", use_container_width=True)

        if counts:
            st.subheader("Class Distribution")
            df = pd.DataFrame(list(counts.items()), columns=["Class", "Count"]).sort_values(by="Count", ascending=False)
            chart_col, table_col = st.columns((2, 1))
            chart_col.bar_chart(df.set_index("Class"), color="#00E676")
            table_col.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Upload a dashcam/street photo above or click **Load Sample Image** to test immediately.")

with tab_vid:
    uploaded_vid = st.file_uploader("Upload street/dashcam footage (.mp4, .mov)", type=["mp4", "mov", "avi"])
    if uploaded_vid is not None and st.button("Start ByteTrack Video Analysis", type="primary"):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read())
        cap = cv2.VideoCapture(tfile.name)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        out = cv2.VideoWriter(out_file, cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
        if not out.isOpened():
            out = cv2.VideoWriter(out_file, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        counting_line_x = int(width * line_ratio)
        counted_ids = set()
        class_counts = {"car": 0, "motor": 0, "truck": 0, "bus": 0, "person": 0}
        direction_counts = {"Left -> Right": 0, "Right -> Left": 0}
        track_history_x = {}
        limit_frames = min(total_frames, max_vid_frames)
        progress = st.progress(0, text="Tracking vehicles...")

        frame_idx = 0
        while cap.isOpened() and frame_idx < limit_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf_threshold, verbose=False)
            res = results[0]
            cv2.line(frame, (counting_line_x, 0), (counting_line_x, height), (0, 255, 255), 2)

            if res.boxes is not None and res.boxes.id is not None:
                for box, track_id, cls_id in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().cpu().numpy(), res.boxes.cls.int().cpu().numpy()):
                    x1, y1, x2, y2 = map(int, box)
                    cls_name = model.names[cls_id]
                    cx = (x1 + x2) // 2
                    color = COLORS.get(cls_name, (200, 200, 200))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"#{track_id} {cls_name}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

                    prev_x = track_history_x.get(track_id, cx)
                    if track_id not in counted_ids:
                        if prev_x < counting_line_x <= cx:
                            counted_ids.add(track_id)
                            direction_counts["Left -> Right"] += 1
                            if cls_name in class_counts:
                                class_counts[cls_name] += 1
                        elif prev_x > counting_line_x >= cx:
                            counted_ids.add(track_id)
                            direction_counts["Right -> Left"] += 1
                            if cls_name in class_counts:
                                class_counts[cls_name] += 1
                    track_history_x[track_id] = cx

            out.write(frame)
            if frame_idx % 10 == 0:
                progress.progress(frame_idx / limit_frames, text=f"Frame {frame_idx}/{limit_frames}...")

        cap.release()
        out.release()
        progress.empty()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cars Counted", class_counts["car"])
        m2.metric("Motorcycles Counted", class_counts["motor"])
        m3.metric("Flow: Left -> Right", direction_counts["Left -> Right"])
        m4.metric("Flow: Right -> Left", direction_counts["Right -> Left"])
        st.video(out_file)
    elif os.path.exists("assets/traffic_analytics_demo.gif"):
        st.caption("Preview of pre-processed ByteTrack traffic flow demo:")
        st.image("assets/traffic_analytics_demo.gif", use_container_width=True)

with tab_bench:
    st.subheader("BDD100K Validation Performance (15 Epochs, YOLOv8s)")
    b1, b2, b3 = st.columns(3)
    b1.metric("Overall mAP@50", "44.4%")
    b2.metric("Car Precision", "74.3%")
    b3.metric("GPU Inference Speed", "2.5 ms / frame")
    if os.path.exists("assets/portfolio_evaluation.png"):
        st.image("assets/portfolio_evaluation.png", caption="Training Curves & Normalized Confusion Matrix", use_container_width=True)
