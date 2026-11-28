"""Reproduce the fine-tuning run. Defaults match the published model.

    python src/train.py --data path/to/bdd100k.yaml

The dataset YAML must point at BDD100K converted to YOLO format with the 10 detection classes.
"""
import argparse

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Dataset YAML (YOLO format, BDD100K 10 classes).")
    ap.add_argument("--base", default="yolov8s.pt", help="Starting checkpoint.")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="simpang-yolov8s")
    args = ap.parse_args()

    YOLO(args.base).train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        project="runs",
        name=args.name,
    )


if __name__ == "__main__":
    main()
