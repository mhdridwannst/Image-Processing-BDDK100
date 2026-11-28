import pandas as pd

from simpang.constants import VEHICLE_CLASSES
from simpang.counting import (
    EVENT_COLUMNS,
    LineCounter,
    class_breakdown,
    direction_labels,
    reference_point,
    survey_table,
)


def test_reference_point_vertical_uses_horizontal_centre():
    assert reference_point((10, 20, 30, 60), vertical=True) == 20


def test_reference_point_horizontal_uses_bottom_edge():
    assert reference_point((10, 20, 30, 60), vertical=False) == 60


def test_direction_labels_follow_orientation():
    assert direction_labels(True) == ("Left to right", "Right to left")
    assert direction_labels(False) == ("Top to bottom", "Bottom to top")


def test_forward_crossing_is_counted_once():
    c = LineCounter(line_px=100)
    assert c.update(1, 90) is None
    assert c.update(1, 110) == "Left to right"
    assert c.update(1, 120) is None
    assert c.counts == {"Left to right": 1, "Right to left": 0}


def test_backward_crossing_is_counted_in_other_direction():
    c = LineCounter(line_px=100)
    c.update(7, 130)
    assert c.update(7, 80) == "Right to left"
    assert c.counts == {"Left to right": 0, "Right to left": 1}


def test_jitter_around_the_line_does_not_double_count():
    c = LineCounter(line_px=100)
    for ref in (90, 110, 95, 105, 99, 101):
        c.update(1, ref)
    assert sum(c.counts.values()) == 1


def test_track_first_seen_past_the_line_is_not_counted():
    c = LineCounter(line_px=100)
    assert c.update(1, 150) is None
    assert c.update(1, 160) is None
    assert sum(c.counts.values()) == 0


def test_point_exactly_on_the_line_belongs_to_the_far_side():
    c = LineCounter(line_px=100)
    c.update(1, 90)
    assert c.update(1, 100) == "Left to right"

    d = LineCounter(line_px=100)
    d.update(2, 100)
    assert d.update(2, 99) == "Right to left"


def test_tracks_are_counted_independently():
    c = LineCounter(line_px=50, vertical=False)
    for tid, (a, b) in {1: (40, 60), 2: (70, 30), 3: (10, 20)}.items():
        c.update(tid, a)
        c.update(tid, b)
    assert c.counts == {"Top to bottom": 1, "Bottom to top": 1}


def test_rider_is_not_a_counted_class():
    assert "rider" not in VEHICLE_CLASSES
    assert "motor" in VEHICLE_CLASSES


def _events(rows):
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def test_survey_table_groups_classes_and_estimates_per_hour():
    ev = _events(
        [
            (1, 0.1, 1, "motor", "Left to right"),
            (2, 0.2, 2, "motor", "Left to right"),
            (3, 0.3, 3, "motor", "Right to left"),
            (4, 0.4, 4, "car", "Right to left"),
            (5, 0.5, 5, "bus", "Left to right"),
            (6, 0.6, 6, "truck", "Left to right"),
        ]
    )
    t = survey_table(ev, "Left to right", "Right to left", duration_s=60)
    assert list(t.index) == ["MC (motorcycles)", "LV (light vehicles)", "HV (heavy vehicles)"]
    assert t.loc["MC (motorcycles)", "Left to right"] == 2
    assert t.loc["MC (motorcycles)", "Total"] == 3
    assert t.loc["MC (motorcycles)", "Estimated per hour"] == 180
    assert t.loc["HV (heavy vehicles)", "Total"] == 2


def test_survey_table_without_duration_has_no_hourly_column():
    ev = _events([(1, 0.1, 1, "car", "Left to right")])
    t = survey_table(ev, "Left to right", "Right to left", duration_s=0)
    assert "Estimated per hour" not in t.columns


def test_survey_table_empty_input_returns_empty_frame():
    t = survey_table(_events([]), "Left to right", "Right to left", 30)
    assert t.empty and "Total" in t.columns


def test_class_breakdown_sorts_by_total():
    ev = _events(
        [
            (1, 0.1, 1, "car", "Left to right"),
            (2, 0.2, 2, "motor", "Left to right"),
            (3, 0.3, 3, "motor", "Right to left"),
        ]
    )
    t = class_breakdown(ev, "Left to right", "Right to left")
    assert list(t.index) == ["motor", "car"]
    assert t.loc["motor", "Total"] == 2
