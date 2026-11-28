# OneTraffic: persepsi jalan untuk lalu lintas Indonesia

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://image-processing-bddk100-h3qgcot84ilocrcstbyxfk.streamlit.app)
[![CI](https://github.com/mhdridwannst/Image-Processing-BDDK100/actions/workflows/ci.yml/badge.svg)](https://github.com/mhdridwannst/Image-Processing-BDDK100/actions/workflows/ci.yml)
![Lisensi](https://img.shields.io/badge/lisensi-AGPL--3.0-blue)

Mendeteksi mobil, sepeda motor, orang, dan rambu pada foto jalan, atau menghitung kendaraan yang melintasi garis pada video.
Model YOLOv8s yang di-fine-tune pada [BDD100K](https://bdd100k.com), dilacak dengan ByteTrack, dan dibungkus aplikasi Streamlit.
English version: [README.md](README.md).

## Fitur

- **Deteksi foto** untuk 10 kelas objek jalan, dengan preset untuk jalan padat, filter kelas, dan ekspor CSV atau PNG.
- **Hitung video** dengan garis vertikal atau horizontal. Setiap kendaraan dihitung sekali berdasarkan ID dari ByteTrack.
- **Ringkasan ala survei lalu lintas**: MC (sepeda motor), LV (kendaraan ringan), HV (kendaraan berat), UM (tidak bermotor), per arah, plus estimasi kasar per jam.
- **Tab Model** berisi metrik validasi, alur kerja, dan keterbatasan model.

## Hasil

Split validasi, 640 px, 15 epoch, Tesla T4.

| Metrik | Nilai |
| --- | --- |
| mAP@50 | 44,4% |
| Presisi kelas car | 74,3% |
| Kecepatan inferensi (T4) | 2,5 ms per frame |

Detail, tujuan penggunaan, dan batasan ada di [model card](MODEL_CARD.md).

### Keterbatasan

- BDD100K adalah rekaman dashcam kota-kota di AS, sehingga lalu lintas Indonesia yang padat motor berada di luar distribusi latih dan confidence cenderung lebih rendah.
- Objek kecil dan jauh sering terlewat pada 640 px. Preset Crowded scene (960 px) membantu, tetapi lebih lambat.
- Hitungan bergantung pada ID tracker. Oklusi berat bisa menyebabkan kendaraan terlewat atau terhitung ganda. Angka per jam hanya ekstrapolasi dari klip pendek.

## Menjalankan

```bash
git clone https://github.com/mhdridwannst/Image-Processing-BDDK100.git
cd Image-Processing-BDDK100
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Dengan Docker (CPU):

```bash
docker build -t simpang .
docker run -p 8501:8501 simpang
```

## Pengembangan

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Latih ulang dengan `python src/train.py --data path/ke/bdd100k.yaml`. Ekspor metrik untuk aplikasi dengan `python src/export_metrics.py models/best.pt path/ke/bdd100k.yaml`.

## Lisensi

AGPL-3.0, karena proyek ini memakai [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) yang berlisensi sama. BDD100K memiliki ketentuan penggunaan sendiri, jadi baca dulu sebelum dipakai di luar riset atau pembelajaran.
