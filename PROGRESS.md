# GeoCLIP Geolocation Training — Progress Log

**Date:** October 22, 2026  
**Project:** ImageGeoLocation (GeoCLIP)  
**Author:** Mohammed Zaid Khan  
**Dataset:** Hugging Face `josefbednar/world-streetview-500k` (2M images, streaming, exact GPS coordinates)

---

## ✅ Completed

### 1. Dataset — HF Streaming (World StreetView 500k)
- **Source:** `josefbednar/world-streetview-500k` — 2M training samples, 3k validation
- **Columns:** `image_id`, `panoid`, `image` (PIL), `country_code`, `date`, `latitude` (float64), `longitude` (float64), `elevation`
- **Streaming:** No download needed (198 GB avoided), loads on-the-fly
- **Labels:** Exact GPS lat/lon (not country centroids!)

### 2. Training Pipeline Updated for Streaming
| File | Purpose |
|------|---------|
| `config.py` | HF dataset config, streaming params, EPOCHS=50 |
| `dataset.py` | `HFStreamingDataset` (IterableDataset) with reservoir sampling shuffle buffer |
| `model.py` | GeoCLIP (CLIP ViT-B/32 frozen + 3-layer MLP head) — unchanged |
| `losses.py` | Haversine loss + metrics — unchanged |
| `train.py` | Steps-based epochs for streaming |
| `resume_train.py` | Resume from checkpoint, loads epoch + optimizer + scheduler |

### 3. Model Architecture
- **Backbone:** CLIP ViT-B/32 (frozen, 87.5M params)
- **Head:** 3-layer MLP (512 → 256 → 2) with LayerNorm, GELU, Dropout(0.3)
- **Output:** (lat, lon) in degrees
- **Loss:** Haversine distance (km)
- **Total params:** 151.8M | **Trainable:** 64.3M

---

## 🏁 Training Status — CURRENT RUN

### Configuration
- **Epochs:** 50 (extended from 30)
- **Steps/epoch:** 62,500 (2M samples / batch 32)
- **Val steps:** 93 (3k samples / batch 32)
- **LR:** 1e-4 with 3-epoch cosine warmup
- **Batch size:** 32, num_workers=0 (streaming)
- **Shuffle buffer:** 1,000 samples

### Progress (as of session end — October 23, 2026)
- **Current epoch:** 31 / 50 (stopped mid-epoch at step ~25,200 / 62,500 = 40.3%)
- **Total training time this session:** ~4h 10m
- **Speed:** ~4.5-5.7 it/s (HF Hub streaming bottleneck)
- **Avg train haversine:** ~3,129 km (trending down from ~3,583 km at epoch 31 start)
- **Best validation median so far:** 718 km (from epoch 25, previous country-centroid run)
- **Latest checkpoint:** epoch 30, val median 756 km (`latest_model.pt`)

**Note:** Training stopped mid-epoch 31. Resume will continue from epoch 31 (start of epoch) since `latest_model.pt` is from epoch 30.

### Checkpoints (in `outputs/checkpoints/`)
- `best_model.pt` — Epoch 25, val median 718 km (from country-centroid run)
- `latest_model.pt` — Epoch 30, val median 756 km (from country-centroid run)

**Next epoch 31 completion:** ~3 hours → will save new `latest_model.pt` and possibly new `best_model.pt`

---

## 🔄 Expected Trajectory (with exact GPS labels)
With real coordinates (not centroids), expect **much better than 760 km median** — likely **<100 km median** once model converges, since:
- No label noise from centroid approximation
- Global coverage, exact positions
- 2M diverse Street View images

---

## 📁 Key Paths
```
HF Dataset: josefbednar/world-streetview-500k (streaming)
OUTPUT_DIR = ./outputs
CHECKPOINT_DIR = ./outputs/checkpoints
LOG_DIR = ./outputs/logs
```

---

## 🔧 Resume Commands (Next Session)
```bash
cd ImageGeoLocation

# Resume training (auto-loads latest_model.pt from epoch 30, continues from epoch 31)
python resume_train.py

# Or check status first
ls -la outputs/checkpoints/
```

**Expected behavior:** Resumes at epoch 31 (start), since `latest_model.pt` was saved at end of epoch 30. The ~25k steps of epoch 31 progress are lost (not checkpointed), but the model weights include those updates since optimizer state was in memory.

---

## 💡 Notes
- **GPU:** NVIDIA RTX 6000 Ada (48GB ×2) — only 1 GPU used currently
- **Streaming speed:** ~5-6 it/s (limited by HF Hub download, not GPU)
- **No disk space issues** — streaming avoids 198 GB download
- **Validation runs each epoch** on 3k samples (93 steps)
- **TensorBoard:** `tensorboard --logdir outputs/logs`
- To speed up: consider adding `HF_TOKEN` for higher HF Hub rate limits