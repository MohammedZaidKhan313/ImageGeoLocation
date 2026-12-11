#!/usr/bin/env python3
"""
Fast contrastive training for GeoCLIP v2 on pre-extracted StreetCLIP embeddings.
Trains in seconds per epoch on GPU (or a few minutes on CPU/MPS).
"""
import argparse
import glob
import math
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from model import GeoCLIPv2, compute_geolocation_metrics


def load_shards(embed_dir: str):
    train_files = sorted(glob.glob(os.path.join(embed_dir, "train_shard_*.pt")))
    if not train_files:
        raise FileNotFoundError(
            f"No train_shard_*.pt files found in {embed_dir}. Run extract_embeddings.py first."
        )

    val_file = os.path.join(embed_dir, "val.pt")
    if not os.path.exists(val_file):
        raise FileNotFoundError(f"Validation file not found: {val_file}")

    train_embeds, train_coords = [], []
    for f in train_files:
        d = torch.load(f, map_location="cpu", weights_only=True)
        train_embeds.append(d["embeddings"])
        train_coords.append(d["coords"])

    train_embeds = torch.cat(train_embeds, dim=0)
    train_coords = torch.cat(train_coords, dim=0)

    val_data = torch.load(val_file, map_location="cpu", weights_only=True)
    val_embeds = val_data["embeddings"]
    val_coords = val_data["coords"]

    print(f"Loaded {train_embeds.shape[0]:,} train samples ({len(train_files)} shards) "
          f"and {val_embeds.shape[0]:,} val samples.")
    return train_embeds, train_coords, val_embeds, val_coords


@torch.no_grad()
def evaluate_gallery(
    net: GeoCLIPv2,
    val_embeds: torch.Tensor,
    val_coords: torch.Tensor,
    gallery_coords: torch.Tensor,
    device: torch.device,
    chunk_size: int = 256,
) -> dict:
    net.eval()

    # Encode gallery GPS points in chunks
    gal_feats = []
    for start in range(0, gallery_coords.shape[0], 4096):
        c_batch = gallery_coords[start : start + 4096].to(device)
        gal_feats.append(net.encode_location(c_batch))
    gal_feats = torch.cat(gal_feats, dim=0)  # (G, D)

    # Match validation images against gallery
    preds = []
    for start in range(0, val_embeds.shape[0], chunk_size):
        e_batch = val_embeds[start : start + chunk_size].to(device)
        img_feats = net.encode_image(e_batch)  # (C, D)
        sims = img_feats @ gal_feats.T  # (C, G)
        top_idx = sims.argmax(dim=-1).cpu()
        preds.append(gallery_coords[top_idx])

    pred_coords = torch.cat(preds, dim=0)
    return compute_geolocation_metrics(pred_coords, val_coords)


def main():
    parser = argparse.ArgumentParser(description="Train GeoCLIP v2 on pre-extracted embeddings.")
    parser.add_argument("--embed-dir", default=config.EMBED_DIR)
    parser.add_argument("--checkpoint-dir", default=config.CHECKPOINT_DIR)
    parser.add_argument("--log-dir", default=config.LOG_DIR)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--gallery-size", type=int, default=config.GALLERY_SIZE)
    parser.add_argument("--device", default=config.DEVICE)
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    writer = SummaryWriter(args.log_dir)

    train_embeds, train_coords, val_embeds, val_coords = load_shards(args.embed_dir)
    num_train = train_embeds.shape[0]

    # Build representative GPS gallery from training coordinates
    g_size = min(args.gallery_size, num_train)
    gen = torch.Generator().manual_seed(42)
    gal_indices = torch.randperm(num_train, generator=gen)[:g_size]
    gallery_coords = train_coords[gal_indices].clone()
    print(f"Built GPS retrieval gallery with {g_size:,} coordinates.")

    # Move training tensors to GPU if they fit comfortably (< 4 GB), otherwise keep on CPU
    if device.type == "cuda" and (train_embeds.numel() * 2) < 4 * (1024 ** 3):
        train_embeds_dev = train_embeds.to(device)
        train_coords_dev = train_coords.to(device)
        on_gpu = True
        print("Cached entire training embedding set in GPU VRAM for maximum speed.")
    else:
        train_embeds_dev = train_embeds
        train_coords_dev = train_coords
        on_gpu = False

    net = GeoCLIPv2().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)

    steps_per_epoch = max(1, num_train // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = config.WARMUP_EPOCHS * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_median = float("inf")
    best_epoch = 0

    print(f"\nTraining GeoCLIP v2 for {args.epochs} epochs ({steps_per_epoch} steps/epoch) on {device}...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        net.train()
        perm = torch.randperm(num_train, device=device if on_gpu else "cpu")
        running_loss = 0.0
        n_steps = 0

        for start in range(0, num_train - args.batch_size + 1, args.batch_size):
            idx = perm[start : start + args.batch_size]
            eb = train_embeds_dev[idx]
            cb = train_coords_dev[idx]
            if not on_gpu:
                eb = eb.to(device, non_blocking=True)
                cb = cb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
                loss = net.forward_contrastive(eb, cb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            n_steps += 1

        avg_loss = running_loss / max(1, n_steps)
        metrics = evaluate_gallery(net, val_embeds, val_coords, gallery_coords, device)
        dt = time.time() - t0

        writer.add_scalar("train/loss", avg_loss, epoch)
        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | Loss: {avg_loss:.4f} | "
            f"Val Median: {metrics['median_km']:.1f} km | Mean: {metrics['mean_km']:.1f} km | "
            f"Acc@25km: {metrics['acc_25km']*100:.1f}% | Acc@100km: {metrics['acc_100km']*100:.1f}% | "
            f"Acc@750km: {metrics['acc_750km']*100:.1f}%"
        )

        ckpt = {
            "epoch": epoch,
            "model_state_dict": net.state_dict(),
            "gallery_coords": gallery_coords,
            "val_metrics": metrics,
            "val_median_km": metrics["median_km"],
            "config": {
                "backbone_name": config.BACKBONE_NAME,
                "backbone_dim": config.BACKBONE_DIM,
                "embed_dim": config.EMBED_DIM,
                "rff_sigmas": config.RFF_SIGMAS,
                "rff_dim": config.RFF_DIM,
            },
        }
        torch.save(ckpt, os.path.join(args.checkpoint_dir, "latest_model.pt"))

        if metrics["median_km"] < best_median:
            best_median = metrics["median_km"]
            best_epoch = epoch
            torch.save(ckpt, os.path.join(args.checkpoint_dir, "best_model.pt"))
            print(f"  -> Saved new best_model.pt (Val Median: {best_median:.1f} km)")

    writer.close()
    print(f"\nDone! Best Val Median: {best_median:.1f} km at epoch {best_epoch}")
    print(f"Best checkpoint saved to: {os.path.join(args.checkpoint_dir, 'best_model.pt')}")


if __name__ == "__main__":
    main()
