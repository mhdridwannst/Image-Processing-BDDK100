"""Shared constants: class palette, which classes are counted, survey groups."""
from __future__ import annotations

# RGB, colour-blind friendly (Okabe-Ito based).
PALETTE: dict[str, tuple[int, int, int]] = {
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

ROAD_YELLOW = (242, 183, 5)

# Only these are tracked and counted. "rider" is left out on purpose: the motorbike
# under a rider is already counted, so counting both would double the motorcycles.
VEHICLE_CLASSES = ["car", "bus", "truck", "train", "motor", "bike"]

# Groups follow the usual Indonesian traffic-count categories (MKJI/PKJI).
SURVEY_GROUP = {
    "motor": "MC",
    "car": "LV",
    "bus": "HV",
    "truck": "HV",
    "bike": "UM",
    "train": "Other",
    "person": "Pedestrian",
}
GROUP_LABEL = {
    "MC": "MC (motorcycles)",
    "LV": "LV (light vehicles)",
    "HV": "HV (heavy vehicles)",
    "UM": "UM (unmotorized)",
    "Other": "Other",
    "Pedestrian": "Pedestrians",
}


def hex_color(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb
