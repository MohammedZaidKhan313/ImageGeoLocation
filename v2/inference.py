#!/usr/bin/env python3
"""
Inference script for GeoCLIP v2.
Runs locally on Mac (MPS/CPU) or GPU using the trained checkpoint + GPS gallery.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

import config
from model import GeoCLIPv2


def load_pipeline(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("config", {})
    backbone_name = model_cfg.get("backbone_name", config.BACKBONE_NAME)

    print(f"Loading backbone ({backbone_name}) on {device}...")
    processor = CLIPImageProcessor.from_pretrained(backbone_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    vision_model = CLIPVisionModelWithProjection.from_pretrained(backbone_name, torch_dtype=dtype).to(device)
    vision_model.eval()

    net = GeoCLIPv2(
        backbone_dim=model_cfg.get("backbone_dim", config.BACKBONE_DIM),
        embed_dim=model_cfg.get("embed_dim", config.EMBED_DIM),
        sigmas=model_cfg.get("rff_sigmas", config.RFF_SIGMAS),
        rff_dim=model_cfg.get("rff_dim", config.RFF_DIM),
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    gallery_coords = ckpt["gallery_coords"]  # (G, 2) on CPU
    print(f"Loaded epoch {ckpt.get('epoch', '?')} (Val median: {ckpt.get('val_median_km', float('nan')):.1f} km)")
    print(f"Precomputing embeddings for {gallery_coords.shape[0]:,} gallery GPS points...")

    gal_feats = []
    with torch.no_grad():
        for start in range(0, gallery_coords.shape[0], 4096):
            c_batch = gallery_coords[start : start + 4096].to(device)
            gal_feats.append(net.encode_location(c_batch).cpu())
    gal_feats = torch.cat(gal_feats, dim=0)  # Keep on CPU or device for fast matmul

    return vision_model, processor, net, gallery_coords, gal_feats.to(device)


@torch.no_grad()
def predict_images(image_paths, vision_model, processor, net, gallery_coords, gal_feats, device, top_k=5):
    results = []
    scale = net.logit_scale.exp().clamp(max=100.0).item()

    for path in image_paths:
        img = Image.open(path).convert("RGB")
        inputs = processor(images=[img], return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
            vis_out = vision_model(pixel_values=pixel_values)
            raw_feat = F.normalize(vis_out.image_embeds.float(), dim=-1)

        img_feat = net.encode_image(raw_feat)  # (1, D)
        sims = (img_feat @ gal_feats.T).squeeze(0)  # (G,)
        probs = F.softmax(sims * scale, dim=-1)

        top_probs, top_idx = torch.topk(probs, k=min(top_k, gallery_coords.shape[0]))
        candidates = []
        for p, idx in zip(top_probs.cpu().tolist(), top_idx.cpu().tolist()):
            lat, lon = gallery_coords[idx].tolist()
            candidates.append({"lat": lat, "lon": lon, "prob": p})

        results.append({"path": path, "top": candidates})

    return results


def main():
    parser = argparse.ArgumentParser(description="GeoCLIP v2 Inference")
    parser.add_argument("images", nargs="+", help="Image path(s) or directory")
    parser.add_argument("-c", "--checkpoint", default=os.path.join(config.CHECKPOINT_DIR, "best_model.pt"))
    parser.add_argument("-d", "--device", default=config.DEVICE)
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("-o", "--output", help="Optional CSV output path")
    args = parser.parse_args()

    device = torch.device(args.device)
    vision_model, processor, net, gallery_coords, gal_feats = load_pipeline(args.checkpoint, device)

    image_paths = []
    for arg in args.images:
        if os.path.isfile(arg):
            image_paths.append(arg)
        elif os.path.isdir(arg):
            for f in sorted(os.listdir(arg)):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                    image_paths.append(os.path.join(arg, f))

    if not image_paths:
        print("No valid images found.")
        return 1

    results = predict_images(image_paths, vision_model, processor, net, gallery_coords, gal_feats, device, args.top_k)

    rows = []
    for r in results:
        best = r["top"][0]
        print(f"\n{r['path']}")
        print(f"  Best: {best['lat']:.5f}, {best['lon']:.5f} (conf: {best['prob']*100:.2f}%)")
        print(f"  Map:  https://maps.google.com/?q={best['lat']:.5f},{best['lon']:.5f}")
        for i, c in enumerate(r["top"][1:], start=2):
            print(f"    #{i}: {c['lat']:.5f}, {c['lon']:.5f} ({c['prob']*100:.2f}%)")
        rows.append({"path": r["path"], "lat": best["lat"], "lon": best["lon"], "confidence": best["prob"]})

    if args.output:
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"\nSaved {len(rows)} predictions to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
