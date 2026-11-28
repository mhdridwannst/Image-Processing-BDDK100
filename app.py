import cv2
import gradio as gr
import pandas as pd
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
model = YOLO(MODEL_PATH)

COLORS = {
    "car": (0, 255, 127),
    "motor": (255, 200, 0),
    "truck": (0, 165, 255),
    "bus": (255, 0, 255),
    "person": (255, 255, 0),
}


def detect_image(image, conf_threshold):
    if image is None:
        return None, pd.DataFrame(columns=["Class", "Count"])

    results = model.predict(image, conf=conf_threshold, verbose=False)
    res = results

    annotated = res.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    counts = {}
    if res.boxes is not None:
        for cls_id in res.boxes.cls.int().cpu().numpy():
            name = model.names[cls_id]
            counts[name] = counts.get(name, 0) + 1

    df = pd.DataFrame(list(counts.items()), columns=["Class", "Count"]).sort_values(
        by="Count", ascending=False
    )
    return annotated_rgb, df


def process_video(video_path, conf_threshold, line_ratio):
    if video_path is None:
        return None, "Please upload a video first."

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = "gradio_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    counting_line_x = int(width * line_ratio)
    counted_ids = set()
    class_counts = {"car": 0, "motor": 0, "truck": 0, "bus": 0, "person": 0}
    direction_counts = {"Left -> Right": 0, "Right -> Left": 0}
    track_history_x = {}

    max_frames = min(total_frames, 300)
    frame_idx = 0

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf_threshold, verbose=False)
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
                label = f"#{track_id} {cls_name}"
                cv2.putText(frame, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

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

    cap.release()
    out.release()

    summary = (
        f"Processed {frame_idx} frames | "
        f"Counts: {class_counts} | "
        f"Flow: {direction_counts}"
    )
    return output_path, summary


with gr.Blocks(title="BDD100K Road Object Detection & Traffic Analytics") as demo:
    gr.Markdown("# BDD100K Road Object Detection & Traffic Analytics")
    gr.Markdown("YOLOv8s + ByteTrack pipeline trained on Berkeley DeepDrive (BDD100K).")

    with gr.Tab("Image Object Detection"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Upload Road Image")
            img_out = gr.Image(type="numpy", label="Detection Result")
        conf_slider = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Confidence Threshold")
        table_out = gr.Dataframe(label="Detected Objects Summary")
        btn_img = gr.Button("Run Detection", variant="primary")
        btn_img.click(detect_image, inputs=[img_in, conf_slider], outputs=[img_out, table_out])

    with gr.Tab("Video Traffic Analytics"):
        with gr.Row():
            vid_in = gr.Video(label="Upload Road Video (max ~10s processed)")
            vid_out = gr.Video(label="Tracked Video Output")
        with gr.Row():
            vid_conf = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Confidence Threshold")
            line_slider = gr.Slider(0.2, 0.8, value=0.50, step=0.05, label="Sensor Line X-Position")
        summary_out = gr.Textbox(label="Traffic Analytics Summary")
        btn_vid = gr.Button("Run Video Tracking", variant="primary")
        btn_vid.click(process_video, inputs=[vid_in, vid_conf, line_slider], outputs=[vid_out, summary_out])

if __name__ == "__main__":
    demo.launch()
