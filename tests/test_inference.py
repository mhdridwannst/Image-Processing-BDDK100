import numpy as np

from simpang.inference import detect


class _T:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def int(self):
        return _T(self.a.astype(int))


class _Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = _T(xyxy), _T(cls), _T(conf)

    def __len__(self):
        return len(self.xyxy.a)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    def __init__(self, boxes):
        self._boxes = boxes
        self.seen = None
        self.kwargs = None

    def predict(self, img, **kwargs):
        self.seen, self.kwargs = img, kwargs
        return [_Result(self._boxes)]


def test_detect_sends_bgr_to_the_model():
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # pure red in RGB
    model = _FakeModel(None)
    detect(model, rgb, conf=0.3, iou=0.5, imgsz=640)
    assert model.seen[..., 2].min() == 255  # red must end up in the last (BGR) channel
    assert model.seen[..., 0].max() == 0


def test_detect_forwards_settings_and_returns_arrays():
    boxes = _Boxes([[1, 2, 3, 4], [5, 6, 7, 8]], [0, 4], [0.9, 0.4])
    model = _FakeModel(boxes)
    det = detect(model, np.zeros((8, 8, 3), np.uint8), conf=0.25, iou=0.6, imgsz=960, class_ids=[0, 4])
    assert model.kwargs["conf"] == 0.25 and model.kwargs["iou"] == 0.6
    assert model.kwargs["imgsz"] == 960 and model.kwargs["classes"] == [0, 4]
    assert len(det) == 2
    assert det.cls_ids.tolist() == [0, 4]
    assert det.latency_ms >= 0


def test_detect_handles_no_detections():
    det = detect(_FakeModel(None), np.zeros((8, 8, 3), np.uint8), 0.3, 0.5, 640)
    assert len(det) == 0 and det.boxes.shape == (0, 4)
