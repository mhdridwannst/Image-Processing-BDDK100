"""Export validation metrics so the Streamlit "Model" tab shows real numbers.

Run once (for example in Colab, where the BDD100K validation set lives):

    python src/export_metrics.py models/best.pt path/to/bdd100k.yaml

It writes assets/metrics.json, which streamlit_app.py reads automatically.
"""
import json
import sys

from ultralytics import YOLO

weights = sys.argv[1] if len(sys.argv) > 1 else "models/best.pt"
data = sys.argv[2] if len(sys.argv) > 2 else "bdd100k.yaml"
gpu_name = sys.argv[3] if len(sys.argv) > 3 else "Tesla T4"

m = YOLO(weights).val(data=data, imgsz=640, split="val", verbose=False)
b = m.box

out = {
    "map50": float(b.map50),
    "map50_95": float(b.map),
    "precision": float(b.mp),
    "recall": float(b.mr),
    "gpu": gpu_name,
    "gpu_ms": round(float(m.speed["inference"]), 1),
    "per_class": {
        m.names[int(cls_id)]: {"ap50": float(b.ap50[k]), "ap50_95": float(b.ap[k])}
        for k, cls_id in enumerate(b.ap_class_index)
    },
}

with open("assets/metrics.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
