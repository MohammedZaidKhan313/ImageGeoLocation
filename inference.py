#!/usr/bin/env python3
"""
Inference script for GeoCLIP geolocation model.
Loads best checkpoint and predicts lat/lon for input images.
"""
import os
import sys
import argparse
import torch
from PIL import Image
from torchvision import transforms

import config
import model


def get_inference_transform():
    """Transform for inference (no augmentation, CLIP normalization)."""
    return transforms.Compose([
        transforms.Resize(config.IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],  # CLIP mean
            std=[0.26862954, 0.26130258, 0.27577711]   # CLIP std
        ),
    ])


def resolve_default_checkpoint():
    """Prefer full local checkpoint if present, otherwise use lightweight GitHub head weights."""
    full_ckpt = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
    if os.path.isfile(full_ckpt):
        return full_ckpt
    head_ckpt = os.path.join(config.BASE_DIR, 'weights', 'best_model_head.pt')
    if os.path.isfile(head_ckpt):
        return head_ckpt
    return full_ckpt


def load_model(checkpoint_path, device):
    """Load GeoCLIP model from full or head-only checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    has_clip_weights = any(k.startswith('clip.') for k in state_dict)
    net = model.GeoCLIP(
        model_name=checkpoint.get('model_name', config.MODEL_NAME),
        hidden_dim=checkpoint.get('hidden_dim', config.HIDDEN_DIM),
        dropout=checkpoint.get('dropout', config.DROPOUT),
        load_pretrained_backbone=not has_clip_weights,
    ).to(device)
    if has_clip_weights:
        net.load_state_dict(state_dict)
    else:
        missing, unexpected = net.load_state_dict(state_dict, strict=False)
        missing_head = [k for k in missing if not k.startswith('clip.')]
        if missing_head or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing_head}, unexpected={unexpected}")
    net.eval()
    print(f"Loaded model from epoch {checkpoint.get('epoch', '?')}")
    val_median = checkpoint.get('val_median_km')
    if isinstance(val_median, (int, float)):
        print(f"Val median: {val_median:.2f} km")
    else:
        print(f"Val median: {val_median}")
    return net


def predict_image(model, image_path, transform, device):
    """Predict lat/lon for a single image."""
    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(device)  # (1, 3, 224, 224)

    with torch.no_grad():
        pred = model(tensor)  # (1, 2)

    lat, lon = pred[0].cpu().tolist()
    return lat, lon


def predict_batch(model, image_paths, transform, device):
    """Predict lat/lon for multiple images."""
    images = []
    valid_paths = []
    for path in image_paths:
        try:
            img = Image.open(path).convert('RGB')
            images.append(transform(img))
            valid_paths.append(path)
        except Exception as e:
            print(f"Failed to load {path}: {e}")

    if not images:
        return []

    batch = torch.stack(images).to(device)  # (B, 3, 224, 224)

    with torch.no_grad():
        preds = model(batch)  # (B, 2)

    results = []
    for i, path in enumerate(valid_paths):
        lat, lon = preds[i].cpu().tolist()
        results.append({'path': path, 'lat': lat, 'lon': lon})
    return results


def format_coords(lat, lon):
    """Format coordinates as DMS and decimal."""
    def dms(deg, is_lat):
        d = int(abs(deg))
        m = int((abs(deg) - d) * 60)
        s = (abs(deg) - d - m/60) * 3600
        hemi = ('N' if deg >= 0 else 'S') if is_lat else ('E' if deg >= 0 else 'W')
        return f"{d}°{m}'{s:.1f}\"{hemi}"
    return f"{lat:.6f}, {lon:.6f}  ({dms(lat, True)}, {dms(lon, False)})"


def main():
    parser = argparse.ArgumentParser(description='GeoCLIP inference')
    parser.add_argument('images', nargs='+', help='Image file(s) or directory')
    parser.add_argument('--checkpoint', '-c',
                        default=resolve_default_checkpoint(),
                        help='Path to model checkpoint')
    parser.add_argument('--device', '-d', default=config.DEVICE,
                        help='Device (cuda/mps/cpu)')
    parser.add_argument('--output', '-o', help='Output CSV file for batch results')
    parser.add_argument('--recursive', '-r', action='store_true',
                        help='Recursively search directories for images')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load model
    net = load_model(args.checkpoint, device)
    transform = get_inference_transform()

    # Collect image paths
    image_paths = []
    for arg in args.images:
        if os.path.isfile(arg):
            image_paths.append(arg)
        elif os.path.isdir(arg):
            for root, _, files in os.walk(arg):
                for f in files:
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                        image_paths.append(os.path.join(root, f))
                if not args.recursive:
                    break
        else:
            print(f"Warning: {arg} not found")

    if not image_paths:
        print("No images found")
        return 1

    print(f"\nProcessing {len(image_paths)} image(s)...\n")

    # Predict
    results = predict_batch(net, image_paths, transform, device)

    # Print results
    for r in results:
        print(f"{r['path']}")
        print(f"  → {format_coords(r['lat'], r['lon'])}")
        print()

    # Save CSV if requested
    if args.output:
        import pandas as pd
        df = pd.DataFrame(results)
        df.to_csv(args.output, index=False)
        print(f"Saved {len(results)} predictions to {args.output}")

    return 0


if __name__ == '__main__':
    sys.exit(main())