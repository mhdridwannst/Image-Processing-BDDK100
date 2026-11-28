import numpy as np

from simpang.annotate import annotate, draw_hud, label_color

NAMES = {0: "car", 1: "motor"}


def _blank(h=200, w=300):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_annotate_returns_a_copy():
    img = _blank()
    out = annotate(img, np.array([[50, 50, 150, 150]]), [0], NAMES, labels=False)
    assert img.sum() == 0
    assert out.sum() > 0


def test_box_is_drawn_on_the_edge_not_inside():
    out = annotate(_blank(), np.array([[50, 50, 150, 150]]), [0], NAMES, labels=False)
    assert out[100, 50].sum() > 0
    assert out[100, 100].sum() == 0


def test_label_chip_at_top_edge_does_not_crash_and_stays_in_frame():
    out = annotate(_blank(), np.array([[10, 0, 80, 60]]), [1], NAMES, confs=[0.9], labels=True)
    assert out.shape == (200, 300, 3)
    assert out[:12, 10:40].sum() > 0


def test_track_ids_and_confidences_are_accepted_together():
    out = annotate(_blank(), np.array([[20, 40, 90, 120]]), [0], NAMES, confs=[0.5], track_ids=[12])
    assert out.sum() > 0


def test_label_colour_contrast():
    assert label_color((240, 228, 66)) == (0, 0, 0)
    assert label_color((0, 114, 178)) == (255, 255, 255)


def test_draw_hud_paints_top_left_in_place():
    img = _blank(720, 1280)
    draw_hud(img, ["Left to right: 3", "Right to left: 1"])
    assert img[2, 2].sum() > 0
    assert img[700, 1200].sum() == 0
