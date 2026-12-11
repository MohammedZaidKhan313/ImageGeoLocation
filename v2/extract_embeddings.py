#!/usr/bin/env python3
"""
Fast resumable embedding extractor for GeoCLIP v2.

Streams `josefbednar/world-streetview-500k`, overlaps HF streaming + image
preprocessing in a background thread with GPU FP16 StreetCLIP inference,
and saves compressed shard files continuously so progress is never lost.
"""
import argparse
import glob
import math
import os
import queue
import threading
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

import config


def _is_valid_coord(lat: float, lon: float) -> bool:
    return (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def _stream_batches(split: str, batch_size: int, max_samples: int, skip_samples: int, processor):
    """
    Background generator yielding (pixel_values, coords) batches via a bounded queue.
    """
    q = queue.Queue(maxsize=6)
    stop_event = threading.Event()

    def producer():
        try:
            ds = load_dataset(config.HF_DATASET_NAME, split=split, streaming=True)
            if skip_samples > 0:
                ds = ds.skip(skip_samples)

            imgs = []
            coords = []
            yielded = 0

            for item in ds:
                if stop_event.is_set():
                    break
                if max_samples > 0 and yielded >= max_samples:
                    break

                try:
                    lat = float(item[config.HF_LAT_COL])
                    lon = float(item[config.HF_LON_COL])
                    if not _is_valid_coord(lat, lon):
                        continue
                    img = item[config.HF_IMAGE_COL]
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                except Exception:
                    continue

                imgs.append(img)
                coords.append([lat, lon])
                yielded += 1

                if len(imgs) >= batch_size:
                    inputs = processor(images=imgs, return_tensors="pt")
                    coord_tensor = torch.tensor(coords, dtype=torch.float32)
                    q.put((inputs["pixel_values"], coord_tensor))
                    imgs = []
                    coords = []

            if imgs and not stop_event.is_set():
                inputs = processor(images=imgs, return_tensors="pt")
                coord_tensor = torch.tensor(coords, dtype=torch.float32)
                q.put((inputs["pixel_values"], coord_tensor))
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(None)

    t = threading.Thread(target=producer, daemon=True)
    t.start()

    try:
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop_event.set()


@torch.no_grad()
def extract_split(
    split: str,
    out_dir: str,
    vision_model: CLIPVisionModelWithProjection,
    processor: CLIPImageProcessor,
    device: torch.device,
    batch_size: int,
    shard_size: int,
    max_samples: int,
    single_file: str = None,
    max_minutes: float = 0.0,
):
    os.makedirs(out_dir, exist_ok=True)

    # Check existing shards to resume cleanly
    existing_shards = sorted(glob.glob(os.path.join(out_dir, f"{split}_shard_*.pt")))
    already_extracted = 0
    next_shard_idx = 0
    if not single_file and existing_shards:
        for p in existing_shards:
            data = torch.load(p, map_location="cpu", weights_only=True)
            already_extracted += data["coords"].shape[0]
        next_shard_idx = len(existing_shards)
        print(f"[{split}] Found {len(existing_shards)} existing shards ({already_extracted:,} samples). Resuming...")

    if single_file and os.path.exists(single_file):
        data = torch.load(single_file, map_location="cpu", weights_only=True)
        print(f"[{split}] Already exists at {single_file} ({data['coords'].shape[0]:,} samples). Skipping.")
        return

    remaining = max_samples - already_extracted if max_samples > 0 else 0
    if max_samples > 0 and remaining <= 0:
        print(f"[{split}] Target {max_samples:,} samples already extracted.")
        return

    embed_buf = []
    coord_buf = []
    buffered = 0
    total_saved = already_extracted
    t0 = time.time()

    pbar = tqdm(total=remaining if max_samples > 0 else None, desc=f"Extracting [{split}]", unit="img")

    for pixel_values, coords in _stream_batches(split, batch_size, remaining, already_extracted, processor):
        pixel_values = pixel_values.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
            outputs = vision_model(pixel_values=pixel_values)
            feats = F.normalize(outputs.image_embeds, dim=-1)

        embed_buf.append(feats.cpu().to(torch.float16))
        coord_buf.append(coords)
        bs = coords.shape[0]
        buffered += bs
        pbar.update(bs)

        if max_minutes > 0 and (time.time() - t0) >= max_minutes * 60.0:
            print(f"\n[{split}] Reached time budget ({max_minutes:.1f} min). Flushing remaining buffer...")
            break

        if not single_file and buffered >= shard_size:
            all_embeds = torch.cat(embed_buf, dim=0)
            all_coords = torch.cat(coord_buf, dim=0)
            shard_path = os.path.join(out_dir, f"{split}_shard_{next_shard_idx:04d}.pt")
            torch.save({"embeddings": all_embeds, "coords": all_coords}, shard_path)
            total_saved += all_coords.shape[0]
            next_shard_idx += 1
            embed_buf.clear()
            coord_buf.clear()
            buffered = 0
            elapsed = time.time() - t0
            rate = (total_saved - already_extracted) / max(elapsed, 1e-6)
            pbar.set_postfix({"saved": f"{total_saved:,}", "img/s": f"{rate:.1f}"})

    pbar.close()

    if buffered > 0:
        all_embeds = torch.cat(embed_buf, dim=0)
        all_coords = torch.cat(coord_buf, dim=0)
        if single_file:
            torch.save({"embeddings": all_embeds, "coords": all_coords}, single_file)
            print(f"[{split}] Saved {all_coords.shape[0]:,} samples to {single_file}")
        else:
            shard_path = os.path.join(out_dir, f"{split}_shard_{next_shard_idx:04d}.pt")
            torch.save({"embeddings": all_embeds, "coords": all_coords}, shard_path)
            total_saved += all_coords.shape[0]
            print(f"[{split}] Saved final shard {shard_path} (total: {total_saved:,})")


def main():
    parser = argparse.ArgumentParser(description="Extract StreetCLIP embeddings from HF streaming dataset.")
    parser.add_argument("--backbone", default=config.BACKBONE_NAME)
    parser.add_argument("--out-dir", default=config.EMBED_DIR)
    parser.add_argument("--batch-size", type=int, default=config.EXTRACT_BATCH_SIZE)
    parser.add_argument("--shard-size", type=int, default=config.SHARD_SIZE)
    parser.add_argument("--max-train", type=int, default=config.MAX_TRAIN_SAMPLES,
                        help="Max training samples to extract (0 = entire 2M dataset)")
    parser.add_argument("--max-val", type=int, default=config.MAX_VAL_SAMPLES)
    parser.add_argument("--max-minutes", type=float, default=0.0,
                        help="Stop extraction cleanly after N minutes (0 = no time limit)")
    parser.add_argument("--device", default=config.DEVICE)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device} | Backbone: {args.backbone}")
    print(f"Saving embeddings to: {args.out_dir}")

    processor = CLIPImageProcessor.from_pretrained(args.backbone)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    vision_model = CLIPVisionModelWithProjection.from_pretrained(args.backbone, torch_dtype=dtype).to(device)
    vision_model.eval()

    # Extract validation split first (only 3,000 images, ~1-2 min)
    extract_split(
        split=config.HF_SPLIT_VAL,
        out_dir=args.out_dir,
        vision_model=vision_model,
        processor=processor,
        device=device,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        max_samples=args.max_val,
        single_file=os.path.join(args.out_dir, "val.pt"),
    )

    # Extract training shards
    extract_split(
        split=config.HF_SPLIT_TRAIN,
        out_dir=args.out_dir,
        vision_model=vision_model,
        processor=processor,
        device=device,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        max_samples=args.max_train,
        max_minutes=args.max_minutes,
    )


if __name__ == "__main__":
    main()
