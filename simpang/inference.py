"""Single-image detection wrapper."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detections:
    boxes: np.ndarray  # (n, 4) xyxy in pixels
    cls_ids: np.ndarray  # (n,) int
    confs: np.ndarray  # (n,)
    latency_ms: float

    def __len__(self) -> int:
        return len(self.boxes)


def detect(model, rgb: np.ndarray, conf: float, iou: float, imgsz: int, class_ids=None) -> Detections:
    """Run the detector on an RGB image.

    Ultralytics treats numpy input as BGR (OpenCV convention), so the array is flipped
    here. Passing RGB silently swaps red and blue and lowers accuracy.
    """
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    t0 = time.perf_counter()
    res = model.predict(bgr, conf=conf, iou=iou, imgsz=imgsz, classes=class_ids, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    if res.boxes is None or len(res.boxes) == 0:
        return Detections(np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0), ms)
    return Detections(
        res.boxes.xyxy.cpu().numpy(),
        res.boxes.cls.int().cpu().numpy(),
        res.boxes.conf.cpu().numpy(),
        ms,
    )
