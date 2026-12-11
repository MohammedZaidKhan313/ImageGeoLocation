#!/usr/bin/env bash
set -euo pipefail

# Configurable via environment variables on Salad Cloud / Colab / RunPod
MAX_TRAIN="${MAX_TRAIN:-600000}"
EXTRACT_MINUTES="${EXTRACT_MINUTES:-240}"   # Stop extraction at 4h so training + upload always completes inside 5h
EPOCHS="${EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-128}"
HF_UPLOAD_REPO="${HF_UPLOAD_REPO:-}"        # Optional: e.g. your-username/geoclip-v2-weights

echo "=== GeoCLIP v2 Pipeline ==="
echo "MAX_TRAIN=${MAX_TRAIN} | EXTRACT_MINUTES=${EXTRACT_MINUTES} | EPOCHS=${EPOCHS}"

# 1. Extract StreetCLIP embeddings (with time budget safety)
python3 extract_embeddings.py \
  --max-train "${MAX_TRAIN}" \
  --max-minutes "${EXTRACT_MINUTES}" \
  --batch-size "${BATCH_SIZE}"

# 2. Train Contrastive GeoCLIP v2 (takes ~2-10 minutes)
python3 train.py --epochs "${EPOCHS}"

# 3. Upload best checkpoint & logs to Hugging Face Hub if configured
if [ -n "${HF_UPLOAD_REPO}" ] && [ -n "${HF_TOKEN:-}" ]; then
  echo "Uploading outputs/checkpoints/best_model.pt to hf://${HF_UPLOAD_REPO}..."
  python3 - <<'PY'
import os
from huggingface_hub import HfApi

repo_id = os.environ["HF_UPLOAD_REPO"]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
api.upload_file(
    path_or_fileobj="outputs/checkpoints/best_model.pt",
    path_in_repo="best_model.pt",
    repo_id=repo_id,
    repo_type="model",
)
api.upload_folder(
    folder_path="outputs/logs",
    path_in_repo="logs",
    repo_id=repo_id,
    repo_type="model",
)
print(f"Uploaded successfully to https://huggingface.co/{repo_id}")
PY
else
  echo "HF_UPLOAD_REPO / HF_TOKEN not set; keeping outputs locally in outputs/."
fi
