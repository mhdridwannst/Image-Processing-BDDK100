# OneTraffic: road perception for Indonesian traffic

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://image-processing-bddk100-h3qgcot84ilocrcstbyxfk.streamlit.app)
[![CI](https://github.com/mhdridwannst/Image-Processing-BDDK100/actions/workflows/ci.yml/badge.svg)](https://github.com/mhdridwannst/Image-Processing-BDDK100/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-blue)

Detect cars, motorbikes, people and signs in a street photo, or count vehicles crossing a line in a video.
A YOLOv8s model fine-tuned on [BDD100K](https://bdd100k.com), tracked with ByteTrack, and wrapped in a Streamlit app.
Indonesian version: [README.id.md](README.id.md).

![Photo detection](assets/screenshots/surabaya.png)

## What it does

- **Photo detection** for 10 road classes, with presets for crowded scenes, a class filter, and CSV or PNG export.
- **Video counting** with a vertical or horizontal line. Each vehicle is counted once, using its ByteTrack ID.
- **Survey summary** that groups crossings into MC (motorcycles), LV (light vehicles), HV (heavy vehicles) and UM (unmotorized), by direction, with a rough hourly estimate.
- **Model tab** with validation metrics, the pipeline, and the known limits.

![Video counting](assets/traffic_analytics_demo.gif)

## How it works

```mermaid
flowchart LR
    A[Photo or video frame] --> B[YOLOv8s detector]
    B --> C[Confidence and NMS filter]
    C --> D[ByteTrack IDs]
    D --> E[Line crossing, once per ID]
    E --> F[Survey summary]
```

Two details that matter for correctness:

- Ultralytics expects BGR arrays. The app converts RGB input before inference (covered by `tests/test_inference.py`).
- `rider` is not counted. The motorbike under a rider is already counted, so counting both would double the motorcycles.

## Results

Validation split, 640 px, 15 epochs, Tesla T4.

| Metric | Value |
| --- | --- |
| mAP@50 | 44.4% |
| Car precision | 74.3% |
| Inference speed (T4) | 2.5 ms per frame |

Per-class numbers appear in the app after running `python src/export_metrics.py`. Details, intended use and limits are in the [model card](MODEL_CARD.md).

### Limitations

- BDD100K is dashcam footage from US cities, so dense motorbike traffic in Indonesia is out of distribution and confidence is lower.
- Small and distant objects are often missed at 640 px. The Crowded scene preset (960 px) helps at the cost of speed.
- Counts rely on tracker IDs. Heavy occlusion can cause a miss or a double count. Per-hour figures extrapolate a short clip and are rough estimates.

## Quick start

```bash
git clone https://github.com/mhdridwannst/Image-Processing-BDDK100.git
cd Image-Processing-BDDK100
pip install -r requirements.txt
streamlit run streamlit_app.py
```

With Docker (CPU):

```bash
docker build -t simpang .
docker run -p 8501:8501 simpang
```

Command line video counting:

```bash
python src/traffic_counter.py --weights models/best.pt --source path/to/video.mp4 --output output.mp4 --conf 0.35
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The counting logic, drawing helpers and the BGR conversion are unit tested and need neither torch nor a GPU.

To retrain: `python src/train.py --data path/to/bdd100k.yaml`. To export metrics for the app: `python src/export_metrics.py models/best.pt path/to/bdd100k.yaml`.

## Project structure

```text
├── streamlit_app.py        UI only
├── simpang/                counting, drawing, inference, video pipeline
├── tests/                  unit tests
├── src/                    train.py, export_metrics.py, traffic_counter.py (CLI)
├── models/best.pt          fine-tuned weights
├── assets/                 screenshots, demo GIF, sample images, metrics.json
├── notebooks/              exploration and training notebooks
├── MODEL_CARD.md
├── Dockerfile
└── .github/workflows/ci.yml
```

## License and credits

Released under AGPL-3.0, because it builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which uses that license. BDD100K has its own terms of use. Check them before any use beyond research or learning.

Built on [BDD100K](https://bdd100k.com), [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and [ByteTrack](https://github.com/ifzhang/ByteTrack).
Sample images in `assets/samples/` are credited in `assets/samples/CREDITS.md`.
