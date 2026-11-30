"""
dataset.py - CIFAR-10 data pipeline for our MobileNetV3 project.

What this file does:
    1. Reads CIFAR-10 images stored as class folders:
           data/cifar10/training/<class>/*.png   (50,000 images)
           data/cifar10/test/<class>/*.png       (10,000 images)
    2. Applies transforms (augmentation for training, normalisation for both).
    3. Serves the images in shuffled mini-batches through DataLoaders.

Used by main.py as:
    from dataset import get_loaders
    train_loader, test_loader = get_loaders("data/cifar10", batch_size=128)

Speed-up on a GPU (fast mode, used automatically when CUDA is available):
    Reading 60,000 small PNG files from disk every epoch is slow on Windows
    (~95 s per epoch). In fast mode all images are read ONCE, saved to
    data/cifar10/cifar10_cache.pt, and kept on the GPU. The same random crop
    (padding 4) and horizontal flip are then applied on the GPU, followed by the
    same normalisation, so the data the model sees is unchanged.

Run on its own:
    python dataset.py --data_dir data/cifar10                  # self-test
    python dataset.py --data_dir data/cifar10 --compute_stats  # print MEAN / STD
"""

import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# 1. Normalisation statistics
# ---------------------------------------------------------------------------
# Per-channel (R, G, B) mean and standard deviation of the 50,000 TRAINING
# images, with pixels scaled to 0-1. Computed once with compute_mean_std()
# below (run: python dataset.py --compute_stats) and fixed here so training
# does not re-read every image on each run. The test set is never used for
# these numbers, to avoid data leakage.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


# ---------------------------------------------------------------------------
# 2. Transforms
# ---------------------------------------------------------------------------
# Training: data augmentation, so the model sees a slightly different version
# of each image every epoch and cannot simply memorise pixels (less overfitting).
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),   # pad to 40x40, cut a random 32x32 piece -> object shifts a little
    transforms.RandomHorizontalFlip(),      # mirror 50% of the time -> a flipped cat is still a cat
    transforms.ToTensor(),                  # PIL image -> tensor [3, 32, 32], pixels 0-255 -> 0-1
    transforms.Normalize(MEAN, STD),        # (x - mean) / std per channel -> values roughly -2 to +2
])

# Test: no randomness, so every evaluation uses the exact same images.
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# ---------------------------------------------------------------------------
# 3. Data loaders (the function main.py calls)
# ---------------------------------------------------------------------------
def get_loaders(data_dir, batch_size=128, num_workers=2, fast=None):
    """Return (train_loader, test_loader) for CIFAR-10 stored as class folders.

    fast=None picks GPU fast mode automatically when CUDA is available.

    data_dir    : folder that contains 'training' and 'test'
    batch_size  : images per mini-batch (128 -> 391 training steps per epoch)
    num_workers : background processes that prepare the next batch
    """
    if fast is None:
        fast = torch.cuda.is_available()
    if fast:
        return get_gpu_loaders(data_dir, batch_size)

    # ImageFolder: each sub-folder name becomes a class label (alphabetical:
    # airplane=0, automobile=1, ..., truck=9).
    train_set = datasets.ImageFolder(f"{data_dir}/training", transform=train_transform)
    test_set = datasets.ImageFolder(f"{data_dir}/test", transform=test_transform)

    # Safety check: wrong folder layout should fail loudly, not train on garbage.
    if train_set.classes != test_set.classes or len(train_set.classes) != 10:
        raise ValueError(
            f"Expected the same 10 classes in training/ and test/, "
            f"got {train_set.classes} and {test_set.classes}"
        )

    use_cuda = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,                          # new random order every epoch
        num_workers=num_workers,
        pin_memory=use_cuda,                   # faster CPU -> GPU copies
        persistent_workers=num_workers > 0,    # keep workers alive between epochs (slow to start on Windows)
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,                         # order does not matter for evaluation
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# 3b. Fast GPU loaders (same data and augmentation, no disk reads per epoch)
# ---------------------------------------------------------------------------
CACHE_NAME = "cifar10_cache.pt"


def _load_or_build_cache(data_dir):
    """Read every image once into uint8 tensors and save them; later runs just load the file."""
    path = os.path.join(data_dir, CACHE_NAME)
    if os.path.exists(path):
        return torch.load(path)
    print("Building the image cache (one time only, about a minute)...")
    cache = {}
    for split in ("training", "test"):
        folder = datasets.ImageFolder(f"{data_dir}/{split}")
        images = torch.empty((len(folder), 3, 32, 32), dtype=torch.uint8)
        labels = torch.empty(len(folder), dtype=torch.long)
        for k, (file_path, label) in enumerate(folder.samples):
            with Image.open(file_path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            images[k] = torch.from_numpy(arr.copy()).permute(2, 0, 1)   # HWC -> CHW
            labels[k] = label
        cache[split] = (images, labels)
        cache["classes"] = folder.classes
    torch.save(cache, path)
    print(f"Saved {path}")
    return cache


class _DatasetInfo:
    """Stands in for loader.dataset: provides len() and the class names."""
    def __init__(self, n, classes):
        self.n, self.classes = n, classes

    def __len__(self):
        return self.n


class GPULoader:
    """Serves (images, labels) batches straight from GPU memory, like a DataLoader."""

    def __init__(self, images, labels, classes, batch_size, train, device):
        self.x = images.to(device)                      # uint8 [N, 3, 32, 32]
        self.y = labels.to(device)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self.batch_size, self.train, self.device = batch_size, train, device
        self.dataset = _DatasetInfo(len(labels), classes)

    def __len__(self):
        return math.ceil(len(self.y) / self.batch_size)

    def _augment(self, x):
        """RandomCrop(32, padding=4) + RandomHorizontalFlip, for a whole batch at once."""
        b, dev = x.shape[0], x.device
        x = F.pad(x, (4, 4, 4, 4))                      # zero padding -> 40 x 40
        top = torch.randint(0, 9, (b,), device=dev)     # random offset 0..8 per image
        left = torch.randint(0, 9, (b,), device=dev)
        r = torch.arange(32, device=dev)
        rows = (top[:, None] + r)[:, None, :, None]
        cols = (left[:, None] + r)[:, None, None, :]
        x = x[torch.arange(b, device=dev)[:, None, None, None],
              torch.arange(3, device=dev)[None, :, None, None], rows, cols]
        flip = torch.rand(b, device=dev) < 0.5           # mirror half of the images
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, device=self.device) if self.train else torch.arange(n, device=self.device)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            x = self.x[idx].float() / 255.0              # pixels 0..1, same as ToTensor()
            if self.train:
                x = self._augment(x)
            yield (x - self.mean) / self.std, self.y[idx]   # same as Normalize(MEAN, STD)


def get_gpu_loaders(data_dir, batch_size=128, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = _load_or_build_cache(data_dir)
    train = GPULoader(*cache["training"], cache["classes"], batch_size, True, device)
    test = GPULoader(*cache["test"], cache["classes"], batch_size, False, device)
    if len(train.dataset.classes) != 10:
        raise ValueError(f"Expected 10 classes, got {train.dataset.classes}")
    return train, test


def get_class_names(data_dir):
    """List of the 10 class names in label order (used for plots / reports)."""
    return datasets.ImageFolder(f"{data_dir}/training").classes


# ---------------------------------------------------------------------------
# 4. Mean / std calculation (run once, results pasted into MEAN / STD above)
# ---------------------------------------------------------------------------
def compute_mean_std(data_dir, num_workers=2):
    """Per-channel mean and std over the TRAINING images only.

    mean = sum(x) / N
    std  = sqrt( sum(x^2) / N - mean^2 )      (Var = E[x^2] - E[x]^2)
    N    = number of pixels per channel = 50,000 x 32 x 32
    """
    # Only ToTensor here: no augmentation and no normalisation.
    train_set = datasets.ImageFolder(f"{data_dir}/training", transform=transforms.ToTensor())
    loader = DataLoader(train_set, batch_size=1000, shuffle=False, num_workers=num_workers)

    total = torch.zeros(3)      # running sum of pixel values, one per channel
    total_sq = torch.zeros(3)   # running sum of squared pixel values, one per channel
    n_pixels = 0

    for images, _ in loader:                          # images: [B, 3, 32, 32]
        total += images.sum(dim=[0, 2, 3])            # sum over batch, height, width -> 3 values
        total_sq += (images ** 2).sum(dim=[0, 2, 3])
        n_pixels += images.shape[0] * images.shape[2] * images.shape[3]

    mean = total / n_pixels
    std = (total_sq / n_pixels - mean ** 2).sqrt()
    return tuple(round(m, 4) for m in mean.tolist()), tuple(round(s, 4) for s in std.tolist())


# ---------------------------------------------------------------------------
# 5. Self-test
# ---------------------------------------------------------------------------
# Runs only with "python dataset.py", not when main.py imports this file.
# On Windows this guard is required when num_workers > 0.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIFAR-10 data pipeline self-test")
    parser.add_argument("--data_dir", default="data/cifar10")
    parser.add_argument("--compute_stats", action="store_true",
                        help="print the training-set MEAN and STD, then exit")
    args = parser.parse_args()

    if args.compute_stats:
        mean, std = compute_mean_std(args.data_dir)
        print("MEAN =", mean)
        print("STD  =", std)
        raise SystemExit

    train_loader, test_loader = get_loaders(args.data_dir)
    print("train images:", len(train_loader.dataset))
    print("test images :", len(test_loader.dataset))
    print("classes     :", train_loader.dataset.classes)
    print("train steps per epoch:", len(train_loader))

    images, labels = next(iter(train_loader))
    print("batch images:", list(images.shape))      # expected [128, 3, 32, 32]
    print("batch labels:", list(labels.shape))      # expected [128]
    print(f"pixel range : {images.min():.2f} to {images.max():.2f}")  # roughly -2 to +2