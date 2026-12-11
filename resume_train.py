#!/usr/bin/env python3
"""
Resume training from latest checkpoint for GeoCLIP with HF streaming dataset.
"""
import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import config
import dataset
import model
import losses


def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, epoch, device, writer=None, max_steps=None):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    running_haversine = 0.0
    num_batches = 0

    if max_steps is None:
        max_steps = config.HF_NUM_TRAIN_SAMPLES // config.BATCH_SIZE

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]", total=max_steps, leave=False)
    for batch_idx, (images, targets) in enumerate(pbar):
        if batch_idx >= max_steps:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            preds = model(images)
            loss = criterion(preds, targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item()
        with torch.no_grad():
            hav_dist = losses.haversine_distance(preds[:, 0], preds[:, 1], targets[:, 0], targets[:, 1])
            running_haversine += hav_dist.mean().item()

        num_batches += 1

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{running_loss/num_batches:.4f}',
            'avg_km': f'{running_haversine/num_batches:.1f}'
        })

        if writer is not None:
            global_step = epoch * max_steps + batch_idx
            writer.add_scalar('train/batch_loss', loss.item(), global_step)
            writer.add_scalar('train/batch_haversine_km', hav_dist.mean().item(), global_step)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)

    avg_loss = running_loss / num_batches if num_batches > 0 else float('inf')
    avg_haversine = running_haversine / num_batches if num_batches > 0 else float('inf')
    return avg_loss, avg_haversine


def validate(model, val_loader, criterion, device, writer=None, epoch=0, max_steps=None):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    num_batches = 0

    if max_steps is None:
        max_steps = config.HF_NUM_VAL_SAMPLES // config.BATCH_SIZE

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]", total=max_steps, leave=False)
        for images, targets in pbar:
            if num_batches >= max_steps:
                break

            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                preds = model(images)
                loss = criterion(preds, targets)

            running_loss += loss.item()
            all_preds.append(preds.cpu())
            all_targets.append(targets.cpu())
            num_batches += 1

            pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})

    if num_batches == 0:
        return float('inf'), {}

    avg_loss = running_loss / num_batches
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    metrics = losses.compute_metrics(all_preds, all_targets)

    if writer is not None:
        writer.add_scalar('val/loss', avg_loss, epoch)
        writer.add_scalar('val/mean_km', metrics['mean_km'], epoch)
        writer.add_scalar('val/median_km', metrics['median_km'], epoch)
        for k in ['acc_1km', 'acc_25km', 'acc_100km', 'acc_500km', 'acc_1000km', 'acc_2500km']:
            writer.add_scalar(f'val/{k}', metrics[k], epoch)

    return avg_loss, metrics


def main():
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    writer = SummaryWriter(config.LOG_DIR)

    print("Loading data (streaming)...")
    train_loader, val_loader, test_loader = dataset.get_dataloaders()

    print("Creating model...")
    net = model.GeoCLIP().to(device)

    if config.USE_HAVERSINE:
        criterion = losses.HaversineLoss()
        print("Using Haversine loss")
    else:
        criterion = nn.MSELoss()
        print("Using MSE loss")

    trainable_params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.LR,
        weight_decay=config.WEIGHT_DECAY
    )
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    steps_per_epoch = config.HF_NUM_TRAIN_SAMPLES // config.BATCH_SIZE
    total_steps = config.EPOCHS * steps_per_epoch
    warmup_steps = config.WARMUP_EPOCHS * steps_per_epoch

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159))).item()

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Load latest checkpoint
    latest_path = os.path.join(config.CHECKPOINT_DIR, 'latest_model.pt')
    if os.path.exists(latest_path):
        print(f"Loading checkpoint from {latest_path}")
        checkpoint = torch.load(latest_path, map_location=device)
        net.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_median = float('inf')  # Will be updated from best_model.pt if exists
        print(f"Resuming from epoch {start_epoch}")
    else:
        print("No checkpoint found, starting from scratch")
        start_epoch = 1
        best_val_median = float('inf')

    # Load best_val_median from best_model.pt if exists
    best_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
    if os.path.exists(best_path):
        best_checkpoint = torch.load(best_path, map_location=device)
        best_val_median = best_checkpoint.get('val_median_km', float('inf'))
        print(f"Best validation median so far: {best_val_median:.2f} km")

    print(f"\nResuming training from epoch {start_epoch} to {config.EPOCHS}...")
    print(f"Steps per epoch: {steps_per_epoch}, Total steps: {total_steps}, Warmup steps: {warmup_steps}")

    if start_epoch > config.EPOCHS:
        print(f"Already completed {config.EPOCHS} epochs. Increase EPOCHS in config.py to continue.")
        return

    for epoch in range(start_epoch, config.EPOCHS + 1):
        train_loss, train_hav = train_one_epoch(
            net, train_loader, criterion, optimizer, scheduler, epoch, device, writer,
            max_steps=steps_per_epoch
        )

        val_loss, val_metrics = validate(
            net, val_loader, criterion, device, writer, epoch,
            max_steps=config.HF_NUM_VAL_SAMPLES // config.BATCH_SIZE
        )

        writer.add_scalar('train/epoch_loss', train_loss, epoch)
        writer.add_scalar('train/epoch_haversine_km', train_hav, epoch)
        writer.add_scalar('val/epoch_loss', val_loss, epoch)

        print(f"\nEpoch {epoch}/{config.EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f} | Train Haversine: {train_hav:.2f} km")
        print(f"  Val Loss:   {val_loss:.4f} | Val Median: {val_metrics['median_km']:.2f} km | "
              f"Mean: {val_metrics['mean_km']:.2f} km")
        print(f"  Acc@1km: {val_metrics['acc_1km']:.3f} | Acc@25km: {val_metrics['acc_25km']:.3f} | "
              f"Acc@100km: {val_metrics['acc_100km']:.3f} | Acc@500km: {val_metrics['acc_500km']:.3f}")

        if val_metrics['median_km'] < best_val_median:
            best_val_median = val_metrics['median_km']
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
            import types
            config_dict = {k: v for k, v in config.__dict__.items()
                          if not k.startswith('_') and not isinstance(v, types.ModuleType)}
            torch.save({
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_median_km': best_val_median,
                'val_metrics': val_metrics,
                'config': config_dict
            }, checkpoint_path)
            print(f"  ✓ Saved best model (median: {best_val_median:.2f} km)")

        latest_path = os.path.join(config.CHECKPOINT_DIR, 'latest_model.pt')
        torch.save({
            'epoch': epoch,
            'model_state_dict': net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_median_km': val_metrics['median_km'],
        }, latest_path)

    print(f"\nTraining complete! Best model at epoch {epoch} with median {best_val_median:.2f} km")

    print("\nEvaluating on test set...")
    checkpoint = torch.load(os.path.join(config.CHECKPOINT_DIR, 'best_model.pt'), map_location=device)
    net.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_metrics = validate(net, test_loader, criterion, device, writer=None, epoch=0,
                                        max_steps=config.HF_NUM_VAL_SAMPLES // config.BATCH_SIZE)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Median: {test_metrics['median_km']:.2f} km | Mean: {test_metrics['mean_km']:.2f} km")
    for k in ['acc_1km', 'acc_25km', 'acc_100km', 'acc_500km', 'acc_1000km', 'acc_2500km']:
        print(f"  {k}: {test_metrics[k]:.3f}")

    writer.close()


if __name__ == "__main__":
    main()