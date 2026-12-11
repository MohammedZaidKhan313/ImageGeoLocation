# GeoCLIP v2 (StreetCLIP + Contrastive Location Encoder)

Upgraded geolocation pipeline designed to produce the strongest possible model within a **~5-hour GPU budget** (Salad Cloud, Colab GPU, RunPod, etc.) and run inference locally on your Mac (Apple M5 MPS).

## Why v2 is dramatically better & faster
1. **StreetCLIP (`geolocal/StreetCLIP`, ViT-L/14 @ 336×336):** 576 visual tokens instead of 49 in ViT-B/32, pre-trained specifically on geo-tagged street-level imagery.
2. **Contrastive GeoCLIP Location Encoder:** Uses 3D unit-sphere coordinates + multi-scale Random Fourier Features (`σ = 1, 16, 256`) + InfoNCE with a 4,096-point GPS negative queue and a 100k GPS retrieval gallery—eliminating regression's "ocean-averaging" failure mode.
3. **Two-stage embedding pipeline:** Extracts StreetCLIP features once into resumable `.pt` shards (`--max-minutes 240` safety cutoff), then trains 40 contrastive epochs in **minutes** instead of 60+ hours.

---

## Option A: Run on Salad GPU (5-hour budget)

Salad Cloud runs stateless Docker containers, so set `HF_TOKEN` + `HF_UPLOAD_REPO` to automatically push `best_model.pt` (~40 MB) to a private Hugging Face repo when training finishes.

### 1. Build & push the Docker image (from your Mac)
```bash
cd Geoguesser/v2
docker build --platform linux/amd64 -t YOUR_DOCKERHUB_USER/geoclip-v2:latest .
docker push YOUR_DOCKERHUB_USER/geoclip-v2:latest
```

### 2. Launch on Salad Cloud
- **Image:** `YOUR_DOCKERHUB_USER/geoclip-v2:latest`
- **GPU:** Any 16 GB+ VRAM GPU (RTX 3090 / 4090 / A4000 / L4)
- **vCPU / RAM:** 4+ vCPU, 16+ GB RAM
- **Environment variables:**
  - `HF_TOKEN=hf_...` (Hugging Face token with write permission; also speeds up dataset streaming)
  - `HF_UPLOAD_REPO=your-hf-username/geoclip-v2-weights`
  - `EXTRACT_MINUTES=240` (stops extraction at 4h so training + upload always finishes inside 5h)

---

## Option B: Run on Google Colab (GPU Runtime — T4 / L4 / A100)

In a Colab GPU notebook:
```python
from google.colab import drive
drive.mount('/content/drive')

!pip install -q transformers datasets huggingface_hub tensorboard tqdm
# Upload Geoguesser/v2 to Drive, then:
%cd /content/drive/MyDrive/Geoguesser/v2
!HF_TOKEN="hf_..." python3 extract_embeddings.py --max-train 400000 --max-minutes 180
!python3 train.py --epochs 40
```

---

## Run Inference Locally on Your Mac (Apple M5 MPS)

1. Download `best_model.pt` from your Hugging Face repo (or Drive) into `Geoguesser/v2/outputs/checkpoints/best_model.pt`.
2. Create a local Python 3.12 environment and run inference:
```bash
cd Geoguesser/v2
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

python3 inference.py ../latvia.webp ../PICT-College-Building-Pune.jpg
```
