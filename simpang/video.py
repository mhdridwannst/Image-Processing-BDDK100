"""Video analysis: ByteTrack tracking, line counting, annotated output."""
from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from .annotate import annotate, draw_count_line, draw_hud
from .counting import EVENT_COLUMNS, LineCounter, reference_point


@dataclass
class VideoResult:
    video: bytes
    events: pd.DataFrame
    frames: int
    duration_s: float
    dirs: tuple[str, str]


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


def analyze_video(
    data: bytes,
    suffix: str,
    weights: str,
    *,
    conf: float,
    iou: float,
    imgsz: int,
    class_ids: list[int],
    vertical: bool,
    line_pos: float,
    stride: int,
    max_frames: int,
    labels: bool = True,
    on_frame: Callable[[int, int, np.ndarray], None] | None = None,
    on_encode: Callable[[], None] | None = None,
) -> VideoResult:
    """Track objects through a video and count line crossings.

    A fresh model instance is created per call: the tracker keeps its state on the
    model object, so sharing one between runs would leak track IDs between videos.
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    names = model.names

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
        counter = LineCounter(line_px, vertical)
        events: list[dict] = []
        processed = read_idx = 0

        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            read_idx += 1
            if (read_idx - 1) % stride:
                continue

            res = model.track(
                frame, persist=True, tracker="bytetrack.yaml",
                conf=conf, iou=iou, imgsz=imgsz, classes=class_ids, verbose=False,
            )[0]
            rgb = np.ascontiguousarray(frame[:, :, ::-1])

            if res.boxes is not None and res.boxes.id is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.int().cpu().numpy()
                cls = res.boxes.cls.int().cpu().numpy()
                for box, tid, cid in zip(boxes, ids, cls):
                    direction = counter.update(int(tid), reference_point(box, vertical))
                    if direction:
                        events.append({
                            "frame": read_idx,
                            "time_s": round(read_idx / fps, 2),
                            "track_id": int(tid),
                            "class": names[int(cid)],
                            "direction": direction,
                        })
                rgb = annotate(rgb, boxes, cls, names, track_ids=ids, labels=labels)

            draw_count_line(rgb, line_px, vertical)
            draw_hud(rgb, [f"{counter.dir_a}: {counter.counts[counter.dir_a]}",
                           f"{counter.dir_b}: {counter.counts[counter.dir_b]}"])

            writer.write(np.ascontiguousarray(rgb[:, :, ::-1]))
            processed += 1
            if on_frame and (processed % 4 == 0 or processed == 1):
                on_frame(processed, target, rgb)

        cap.release()
        writer.release()
        if on_encode:
            on_encode()

        final_path = to_browser_mp4(raw_path, os.path.join(tmp, "final.mp4"))
        with open(final_path, "rb") as f:
            video_bytes = f.read()

    return VideoResult(
        video=video_bytes,
        events=pd.DataFrame(events, columns=EVENT_COLUMNS),
        frames=processed,
        duration_s=processed * stride / fps,
        dirs=(counter.dir_a, counter.dir_b),
    )
