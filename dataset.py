"""
Dataset module for GeoCLIP training with Hugging Face streaming
"""
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torchvision import transforms
from datasets import load_dataset
import config


class HFStreamingDataset(IterableDataset):
    """IterableDataset wrapper for HF streaming with shuffling buffer"""

    def __init__(self, hf_dataset, transform=None, is_train=True, buffer_size=10000):
        self.hf_dataset = hf_dataset
        self.transform = transform
        self.is_train = is_train
        self.buffer_size = buffer_size

    def __iter__(self):
        import random
        buffer = []

        for item in self.hf_dataset:
            # Extract image and coordinates
            image = item[config.HF_IMAGE_COL]
            lat = float(item[config.HF_LAT_COL])
            lon = float(item[config.HF_LON_COL])

            # Apply transform
            if self.transform:
                image = self.transform(image)

            target = torch.tensor([lat, lon], dtype=torch.float32)

            if self.is_train:
                # Reservoir sampling for streaming shuffle
                if len(buffer) < self.buffer_size:
                    buffer.append((image, target))
                    # Yield immediately while filling buffer for faster startup
                    yield (image, target)
                else:
                    idx = random.randrange(len(buffer) + 1)
                    if idx < len(buffer):
                        yield buffer[idx]
                        buffer[idx] = (image, target)
                    else:
                        yield (image, target)
            else:
                # Validation: no shuffle needed
                yield (image, target)

        # Yield remaining buffer (shuffled for training)
        if self.is_train and buffer:
            random.shuffle(buffer)
            for item in buffer:
                yield item


def get_transforms(is_train=True):
    """Get train/val transforms"""
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                config.IMG_SIZE,
                scale=config.RANDOM_CROP_SCALE,
                interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=config.COLOR_JITTER,
                contrast=config.COLOR_JITTER,
                saturation=config.COLOR_JITTER,
                hue=0.1
            ),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
            ], p=config.GAUSSIAN_BLUR_PROB),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],  # CLIP mean
                std=[0.26862954, 0.26130258, 0.27577711]   # CLIP std
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(config.IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(config.IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ])


def get_dataloaders():
    """Get train, val, test dataloaders from HF streaming"""
    print(f"Loading HF dataset: {config.HF_DATASET_NAME} (streaming={config.HF_STREAMING})")

    # Load train split
    train_ds = load_dataset(
        config.HF_DATASET_NAME,
        split=config.HF_SPLIT_TRAIN,
        streaming=config.HF_STREAMING
    )

    # Load val split
    val_ds = load_dataset(
        config.HF_DATASET_NAME,
        split=config.HF_SPLIT_VAL,
        streaming=config.HF_STREAMING
    )

    # Wrap in IterableDataset for shuffling
    train_iterable = HFStreamingDataset(
        train_ds,
        transform=get_transforms(is_train=True),
        is_train=True,
        buffer_size=config.STREAM_BUFFER_SIZE
    )
    val_iterable = HFStreamingDataset(
        val_ds,
        transform=get_transforms(is_train=False),
        is_train=False,
        buffer_size=config.STREAM_BUFFER_SIZE
    )

    # DataLoaders - use 0 workers for streaming to avoid multiprocessing overhead
    use_pin_memory = config.DEVICE == "cuda"
    train_loader = DataLoader(
        train_iterable,
        batch_size=config.BATCH_SIZE,
        num_workers=0,  # streaming datasets don't work well with multiprocessing
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_iterable,
        batch_size=config.BATCH_SIZE,
        num_workers=0,
        pin_memory=use_pin_memory,
    )

    # For test, use a subset of val (or separate split if available)
    test_loader = val_loader  # Using val as test for now

    print(f"Train: streaming (~{config.HF_NUM_TRAIN_SAMPLES} samples)")
    print(f"Val: streaming (~{config.HF_NUM_VAL_SAMPLES} samples)")

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test loading
    train_loader, val_loader, test_loader = get_dataloaders()

    # Test one batch
    for images, targets in train_loader:
        print(f"Batch images: {images.shape}")
        print(f"Batch targets: {targets.shape}")
        print(f"Sample target: {targets[0]}")
        break