# ImageGeoLocation (GeoCLIP)

Global street-view image geolocation system built with PyTorch and CLIP vision encoders. Given a single street-level photo, the model predicts geographic GPS coordinates `(latitude, longitude)` and visualizes the predicted location on an interactive world map.

Built by **[Mohammed Zaid Khan](https://github.com/MohammedZaidKhan313)**.

---

## Highlights

- **Interactive Drag-and-Drop Web App (`app.py`):** Drop, browse, or paste (`Ctrl/Cmd + V`) any image to predict GPS coordinates, inspect DMS/decimal readouts, jump to Google Maps, and view the pin on an interactive Leaflet map.
- **Offline-Capable Inference (`inference.py` & `app.py`):** Automatically loads CLIP weights stored inside `best_model.pt` without needing to re-download the backbone from Hugging Face Hub.
- **Cross-Platform Acceleration:** Supports NVIDIA CUDA, Apple Silicon (`mps`), and CPU.
- **Streaming Training Pipeline (`train.py`, `resume_train.py`, `dataset.py`):** Streams `josefbednar/world-streetview-500k` (~2M images with exact GPS labels) using reservoir-sampling shuffling, Haversine distance loss, and TensorBoard logging.
- **Upgraded Contrastive Pipeline (`v2/`):** Uses `geolocal/StreetCLIP` (`ViT-L/14 @ 336×336`) + a 3D unit-sphere multi-scale Random Fourier Feature location encoder (`σ = 1, 16, 256`) + InfoNCE contrastive alignment against a 100k GPS retrieval gallery—eliminating regression's mode-averaging issue and enabling full training in minutes once embeddings are cached.

---

## Architecture Overview

### v1 — Regression GeoCLIP (`model.py`, `losses.py`)
```
Input Image (224×224×3)
   │
   ▼
CLIP ViT-B/32 Vision Encoder (Frozen, 87.5M params)
   │ 512-d pooled embedding
   ▼
3-Layer MLP Head (512 → 512 → 256 → 2, LayerNorm + GELU + Dropout 0.3)
   │
   ▼
Predicted (latitude, longitude)  ──►  Haversine Distance Loss (km)
```

### v2 — Contrastive GeoCLIP (`v2/`)
```
Image ──► StreetCLIP ViT-L/14-336 (768-d) ──► Residual Adapter (512-d) ─┐
                                                                        ├──► Cosine Similarity / InfoNCE
GPS (lat, lon) ──► Unit Sphere (x,y,z) ──► Multi-scale RFF + MLPs (512-d)┘     + 100k GPS Gallery Retrieval
```

---

## Quick Start (Web App & CLI)

### 1. Clone the repository
```bash
git clone https://github.com/MohammedZaidKhan313/ImageGeoLocation.git
cd ImageGeoLocation
```

### 2. Set up Python environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Model weights (included)
Lightweight trained regression-head weights (`weights/best_model_head.pt`, ~2 MB) are **included in this repository** and load automatically—on first run, the frozen `openai/clip-vit-base-patch32` backbone is fetched from Hugging Face Hub.
*(If you have the full standalone 583 MB checkpoint, place it at `outputs/checkpoints/best_model.pt` for completely offline loading.)*

### 4. Launch the Drag-and-Drop Web App
```bash
python app.py
```
Your browser will open automatically at `http://127.0.0.1:8000` (if port `8000` is busy, `app.py` automatically selects the next available port, or pass `--port 8080`).

### 5. CLI Inference
```bash
# Single image
python inference.py latvia.webp

# Batch directory export to CSV
python inference.py path/to/images --recursive --output predictions.csv
```

---

## Training & Reproducibility

### Streaming Training (v1)
```bash
# Start fresh training on josefbednar/world-streetview-500k
python train.py

# Resume from latest checkpoint
python resume_train.py

# Monitor metrics
tensorboard --logdir outputs/logs
```

### Fast Cloud GPU / Salad / Colab Pipeline (v2)
See [`v2/README.md`](v2/README.md) for instructions on extracting StreetCLIP embeddings with a time-budget cutoff (`--max-minutes`) and training the contrastive model on Salad Cloud or Google Colab.

---

## Project Structure

```
ImageGeoLocation/
├── app.py                        # Local drag-and-drop web app + /api/predict endpoint
├── static/index.html             # Frontend UI with interactive Leaflet map
├── inference.py                  # CLI inference tool
├── model.py                      # GeoCLIP & GeoCLIPClassification architectures
├── losses.py                     # Haversine, WeightedHaversine, Combined & Grid losses
├── dataset.py                    # Hugging Face streaming IterableDataset + transforms
├── train.py / resume_train.py    # Training & checkpoint-resume scripts
├── create_coords_csv.py          # Country-centroid CSV generator for local datasets
├── config.py                     # Portable paths & CUDA/MPS/CPU device selection
├── weights/best_model_head.pt    # Trained regression head weights (epoch 25, ~2 MB)
├── v2/                           # StreetCLIP + Contrastive GeoCLIP pipeline & Dockerfile
├── docs/SURVEY_PAPER.md          # Methodology & experimental notes
├── PROGRESS.md                   # Training progress log
├── requirements.txt
└── .gitignore
```

---

## Tech Stack
- **PyTorch** & **Torchvision**
- **Hugging Face Transformers** (`openai/clip-vit-base-patch32`, `geolocal/StreetCLIP`) & **Datasets**
- **Leaflet.js** & **OpenStreetMap** for interactive map visualization
- **TensorBoard**, **Pillow**, **Pandas**, **tqdm**

---

## Author
**Mohammed Zaid Khan** — [GitHub](https://github.com/MohammedZaidKhan313)
