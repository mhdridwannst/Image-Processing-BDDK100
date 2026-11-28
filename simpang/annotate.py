"""Drawing helpers. Every function works on RGB uint8 arrays."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from .constants import PALETTE, ROAD_YELLOW

FONT = cv2.FONT_HERSHEY_SIMPLEX


def label_color(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white text, whichever reads better on the given background."""
    r, g, b = rgb
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 160 else (255, 255, 255)


def annotate(
    rgb: np.ndarray,
    boxes: np.ndarray,
    cls_ids: Sequence[int],
    names: Mapping[int, str],
    confs: Sequence[float] | None = None,
    track_ids: Sequence[int] | None = None,
    labels: bool = True,
) -> np.ndarray:
    """Thin boxes with small label chips. Scales with image size. Returns a copy."""
    out = np.ascontiguousarray(rgb.copy())
    h, w = out.shape[:2]
    s = max(w, h) / 1280
    thick = max(1, int(round(1.6 * s)))
    fscale = float(np.clip(0.42 * s, 0.34, 0.8))
    pad = 2

    for i, (box, cid) in enumerate(zip(boxes, cls_ids)):
        x1, y1, x2, y2 = (int(v) for v in box)
        name = names[int(cid)]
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


def draw_count_line(rgb: np.ndarray, line_px: int, vertical: bool) -> None:
    """Draw the counting line in place."""
    h, w = rgb.shape[:2]
    thick = max(2, h // 300)
    if vertical:
        cv2.line(rgb, (line_px, 0), (line_px, h), ROAD_YELLOW, thick)
    else:
        cv2.line(rgb, (0, line_px), (w, line_px), ROAD_YELLOW, thick)


def draw_hud(rgb: np.ndarray, lines: list[str]) -> None:
    """Small dark panel in the top-left corner, drawn in place."""
    s = max(rgb.shape[:2]) / 1280
    fs = float(np.clip(0.55 * s, 0.45, 1.0))
    pad = int(8 * s) + 2
    sizes = [cv2.getTextSize(t, FONT, fs, 1)[0] for t in lines]
    line_h = max(sz[1] for sz in sizes) + int(8 * s) + 2
    box_w = max(sz[0] for sz in sizes) + 2 * pad
    cv2.rectangle(rgb, (0, 0), (box_w, line_h * len(lines) + pad), (30, 36, 41), -1)
    for i, t in enumerate(lines):
        cv2.putText(rgb, t, (pad, pad + line_h * (i + 1) - int(6 * s)), FONT, fs, (255, 255, 255), 1, cv2.LINE_AA)
