import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="BDD100K Road Object Detection & Traffic Analytics",
    layout="wide",
)

COLORS = {
    "car": (0, 255, 127),
    "motor": (255, 200, 0),
    "truck": (0, 165, 255),
    "bus": (255, 0, 255),
    "person": (255, 255, 0),
}


@st.cache_resource
def load_model():
    return YOLO("models/best.pt")


model = load_model()

st.title("BDD100K Road Object Detection & Traffic Analytics")
st.caption("End-to-end YOLOv8s + ByteTrack computer vision pipeline trained on Berkeley DeepDrive (BDD100K).")

tab1, tab2 = st.tabs(["Image Object Detection", "Video Traffic Analytics"])

# --- TAB 1: IMAGE DETECTION ---
with tab1:
    conf_img = st.slider("Confidence Threshold", 0.10, 0.90, 0.35, 0.05, key="img_conf")
    uploaded_img = st.file_uploader("Upload a road image (.jpg, .png)", type=["jpg", "jpeg", "png"])

    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img).convert("RGB")
        img_array = np.array(pil_img)

        with st.spinner("Running YOLOv8 inference..."):
            results = model.predict(img_array, conf=conf_img, verbose=False)
            res = results
            annotated_bgr = res.plot()
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        col1.image(pil_img, caption="Original Image", use_container_width=True)
        col2.image(annotated_rgb, caption="Detected Objects", use_container_width=True)

        counts = {}
        if res.boxes is not None:
            for cls_id in res.boxes.cls.int().cpu().numpy():
                name = model.names[cls_id]
                counts[name] = counts.get(name, 0) + 1

        if counts:
            st.subheader("Detection Summary")
            df = pd.DataFrame(list(counts.items()), columns=["Class", "Count"]).sort_values(
                by="Count", ascending=False
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No objects detected above the selected confidence threshold.")

# --- TAB 2: VIDEO TRACKING & BIDIRECTIONAL ANALYTICS ---
with tab2:
    col_set1, col_set2 = st.columns(2)
    conf_vid = col_set1.slider("Confidence Threshold", 0.10, 0.90, 0.35, 0.05, key="vid_conf")
    line_ratio = col_set2.slider("Vertical Sensor Line Position (X)", 0.20, 0.80, 0.50, 0.05)

    uploaded_vid = st.file_uploader("Upload a road video (.mp4, .mov)", type=["mp4", "mov", "avi"])

    if uploaded_vid is not None and st.button("Run ByteTrack Analytics", type="primary"):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read())

        cap = cv2.VideoCapture(tfile.name)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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

        max_frames = min(total_frames, 300)
        progress = st.progress(0, text="Tracking vehicles across frames...")

        frame_idx = 0
        while cap.isOpened() and frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf_vid, verbose=False)
            res = results

            cv2.line(frame, (counting_line_x, 0), (counting_line_x, height), (0, 255, 255), 2)

            if res.boxes is not None and res.boxes.id is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                track_ids = res.boxes.id.int().cpu().numpy()
                cls_ids = res.boxes.cls.int().cpu().numpy()

                for box, track_id, cls_id in zip(boxes, track_ids, cls_ids):
                    x1, y1, x2, y2 = map(int, box)
                    cls_name = model.names[cls_id]
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    color = COLORS.get(cls_name, (200, 200, 200))

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"#{track_id} {cls_name}", (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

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
                progress.progress(frame_idx / max_frames, text=f"Processing frame {frame_idx}/{max_frames}...")

        cap.release()
        out.release()
        progress.empty()

        st.success(f"Processed {frame_idx} frames successfully.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cars", class_counts["car"])
        m2.metric("Motorcycles", class_counts["motor"])
        m3.metric("Left -> Right", direction_counts["Left -> Right"])
        m4.metric("Right -> Left", direction_counts["Right -> Left"])

        st.video(out_file)
