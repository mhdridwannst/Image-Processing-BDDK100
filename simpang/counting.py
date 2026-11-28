"""Line-crossing logic and survey tables. No UI and no model code, so it is easy to test."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from .constants import GROUP_LABEL, SURVEY_GROUP

EVENT_COLUMNS = ["frame", "time_s", "track_id", "class", "direction"]


def direction_labels(vertical: bool) -> tuple[str, str]:
    """Names for crossing the line in the increasing and decreasing direction."""
    return ("Left to right", "Right to left") if vertical else ("Top to bottom", "Bottom to top")


def reference_point(box: Sequence[float], vertical: bool) -> float:
    """The coordinate that is compared with the line.

    Vertical line: horizontal centre of the box. Horizontal line: bottom edge of the
    box, which is where a vehicle touches the road.
    """
    x1, _, x2, y2 = box
    return (x1 + x2) / 2 if vertical else float(y2)


@dataclass
class LineCounter:
    """Counts each track ID at most once, the first time it changes side of the line.

    A track that first appears already past the line is not counted, because there is
    no evidence it crossed. A point exactly on the line belongs to the far side.
    """

    line_px: float
    vertical: bool = True
    counts: dict[str, int] = field(init=False)
    _last: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _counted: set[int] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.dir_a, self.dir_b = direction_labels(self.vertical)
        self.counts = {self.dir_a: 0, self.dir_b: 0}

    def update(self, track_id: int, ref: float) -> str | None:
        """Feed one observation. Returns the direction name if this call counted a crossing."""
        prev = self._last.get(track_id)
        self._last[track_id] = ref
        if prev is None or track_id in self._counted:
            return None

        was_after, is_after = prev >= self.line_px, ref >= self.line_px
        if was_after == is_after:
            return None

        direction = self.dir_a if is_after else self.dir_b
        self._counted.add(track_id)
        self.counts[direction] += 1
        return direction


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame(columns=EVENT_COLUMNS)


def survey_table(events: pd.DataFrame, dir_a: str, dir_b: str, duration_s: float = 0.0) -> pd.DataFrame:
    """Crossings by survey group (MC, LV, HV, UM) and direction, with an hourly estimate."""
    if events.empty:
        return pd.DataFrame(columns=[dir_a, dir_b, "Total"])

    groups = events["class"].map(SURVEY_GROUP).fillna("Other")
    table = pd.crosstab(groups, events["direction"]).reindex(columns=[dir_a, dir_b], fill_value=0)
    table["Total"] = table.sum(axis=1)
    if duration_s > 0:
        table["Estimated per hour"] = (table["Total"] * 3600 / duration_s).round().astype(int)
    table = table.loc[[g for g in GROUP_LABEL if g in table.index]].rename(index=GROUP_LABEL)
    table.index.name = "Group"
    return table


def class_breakdown(events: pd.DataFrame, dir_a: str, dir_b: str) -> pd.DataFrame:
    """Crossings by detector class and direction."""
    if events.empty:
        return pd.DataFrame(columns=[dir_a, dir_b, "Total"])
    table = pd.crosstab(events["class"], events["direction"]).reindex(columns=[dir_a, dir_b], fill_value=0)
    table["Total"] = table.sum(axis=1)
    return table.sort_values("Total", ascending=False)
