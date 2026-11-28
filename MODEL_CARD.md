# Model card: Simpang YOLOv8s (BDD100K)

## Summary

A YOLOv8s object detector fine-tuned on the BDD100K detection data for 10 road classes:
`car`, `bus`, `truck`, `train`, `motor`, `bike`, `person`, `rider`, `traffic light`, `traffic sign`.
It is paired with ByteTrack to count vehicles crossing a line in video.

## Training

| Item | Value |
| --- | --- |
| Base model | YOLOv8s pretrained checkpoint |
| Epochs, image size, batch | 15, 640 px, 16 |
| Hardware | NVIDIA Tesla T4 |
| Data | BDD100K detection images and labels, converted to YOLO format |
| Training subset | [fill in: full dataset or subset, number of train and val images] |

The command that reproduces the run is in `src/train.py`.

## Evaluation

Measured on the BDD100K validation split at 640 px.

| Metric | Value |
| --- | --- |
| mAP@50 | 44.4% |
| Car precision | 74.3% |
| Inference speed on Tesla T4 | 2.5 ms per frame |

Per-class numbers: run `python src/export_metrics.py` and read `assets/metrics.json`. The Model tab of the app shows them once that file exists.

## Intended use

- Learning, demos and portfolio work on road scene perception.
- Rough vehicle counts from short clips, for example to explore traffic flow.

## Out of scope

- Safety-critical use such as driver assistance or autonomous driving.
- Official traffic surveys, enforcement, or any decision about individuals. Counts come from tracker IDs and can be off when vehicles occlude each other.

## Known limitations

- **Domain gap.** BDD100K is dashcam footage from US cities. Dense motorbike traffic as seen in Indonesia is outside the training distribution, so recall and confidence are lower there.
- **Small objects.** At 640 px, distant motorbikes, pedestrians and signs are often missed. A larger inference size helps at the cost of speed.
- **Short training.** 15 epochs is a short schedule. Accuracy would likely improve with a longer one.
- **Conditions.** Night, heavy rain and glare were not evaluated separately.

## Privacy

Street imagery can contain faces and licence plates. The app processes uploads in memory or in a temporary folder that is deleted after the run, and does not store them. Do not upload footage you do not have the right to use.

## License

Ultralytics YOLO and models trained with it are released under AGPL-3.0, so this repository is published under AGPL-3.0 with its full source. BDD100K has its own terms of use, which you should read before any use beyond research or learning.
