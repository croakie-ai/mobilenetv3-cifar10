"""
main.py - train and evaluate MobileNetV3Mini on CIFAR-10.

One run = one optimizer + one learning rate, for a number of epochs.
Each epoch: train on all 391 batches, then evaluate on the 10,000 test images,
then append one row to logs/<run>.csv.

Examples:
    python main.py --opt adam --lr 1e-3                 # full run (150 epochs)
    python main.py --opt adam --lr 1e-3 --epochs 2      # smoke test
    python main.py --opt sgdm --lr 1e-5 --resume        # continue an interrupted run
    python main.py --dummy --epochs 2                   # test the loop with fake data + tiny model

Run names / CSV files:
    sgd  1e-3 -> logs/sgd_lr0.001.csv     sgd  1e-5 -> logs/sgd_lr1e-05.csv
    sgdm 1e-3 -> logs/sgdm_lr0.001.csv    sgdm 1e-5 -> logs/sgdm_lr1e-05.csv
    adam 1e-3 -> logs/adam_lr0.001.csv    adam 1e-5 -> logs/adam_lr1e-05.csv

CSV columns: epoch, train_loss, train_acc, test_loss, test_acc, epoch_time_sec (accuracy in %)
"""

import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from loss import get_loss

CSV_COLUMNS = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "epoch_time_sec"]


# ---------------------------------------------------------------------------
# Settings from the command line
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train MobileNetV3Mini on CIFAR-10")
    p.add_argument("--opt", choices=["sgd", "sgdm", "adam"], default="adam",
                   help="sgd = plain SGD, sgdm = SGD with momentum 0.9, adam = Adam")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate (1e-3 or 1e-5)")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--data_dir", default="data/cifar10")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--save_every", type=int, default=10, help="save a checkpoint every N epochs")
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>_last.pt if it exists")
    p.add_argument("--dummy", action="store_true", help="fake data + tiny model, to test this file alone")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Reproducibility and device
# ---------------------------------------------------------------------------
def set_seed(seed):
    """Same seed -> same initial weights and same data order in every run,
    so the only differences between the 6 runs are the optimizer and the LR."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")                     # NVIDIA GPU (your RTX 3050)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")                      # Apple-silicon GPU
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Data + model (real, or fake for --dummy)
# ---------------------------------------------------------------------------
def build_data_and_model(args):
    if args.dummy:
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
        fake = datasets.FakeData(size=512, image_size=(3, 32, 32), num_classes=10,
                                 transform=transforms.ToTensor())
        train_loader = DataLoader(fake, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(fake, batch_size=args.batch_size, shuffle=False)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
    else:
        # Imported here so --dummy works even before dataset.py / model.py exist
        from dataset import get_loaders
        from model import MobileNetV3Mini
        train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers)
        model = MobileNetV3Mini(num_classes=10)
    return train_loader, test_loader, model


def build_optimizer(name, params, lr):
    """The three optimizers compared in the assignment (no weight decay, no LR schedule)."""
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0)
    if name == "sgdm":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# One epoch of training / one pass of evaluation
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()                       # dropout ON, BatchNorm uses batch statistics
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)   # clear gradients from the last step
        logits = model(images)                  # forward pass: [B, 10]
        loss = criterion(logits, labels)        # cross-entropy
        loss.backward()                         # backpropagation: dLoss/dWeights
        optimizer.step()                        # update the weights

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, 100.0 * correct / seen


@torch.no_grad()                        # no gradients needed -> faster, less memory
def evaluate(model, loader, criterion, device):
    model.eval()                        # dropout OFF, BatchNorm uses running statistics
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, 100.0 * correct / seen


# ---------------------------------------------------------------------------
# CSV log helpers
# ---------------------------------------------------------------------------
def keep_rows_up_to(csv_path, last_epoch):
    """When resuming, drop log rows written after the checkpoint (they will be redone)."""
    if not os.path.exists(csv_path):
        return
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= last_epoch]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def append_row(csv_path, row):
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True   # let cuDNN pick the fastest conv algorithms

    run_name = f"{args.opt}_lr{args.lr:g}" + ("_dummy" if args.dummy else "")
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    csv_path = os.path.join(args.log_dir, f"{run_name}.csv")
    ckpt_path = os.path.join(args.ckpt_dir, f"{run_name}_last.pt")

    train_loader, test_loader, model = build_data_and_model(args)
    model = model.to(device)
    criterion = get_loss()
    optimizer = build_optimizer(args.opt, model.parameters(), args.lr)

    start_epoch = 1
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        keep_rows_up_to(csv_path, ckpt["epoch"])
        print(f"Resumed {run_name} from epoch {ckpt['epoch']}")
    elif os.path.exists(csv_path):
        os.remove(csv_path)                      # fresh run -> fresh log

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Run {run_name} | device {device} | params {n_params:,} | "
          f"epochs {start_epoch}-{args.epochs} | {len(train_loader)} batches/epoch")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        epoch_time = time.time() - t0

        append_row(csv_path, {
            "epoch": epoch,
            "train_loss": f"{train_loss:.4f}", "train_acc": f"{train_acc:.2f}",
            "test_loss": f"{test_loss:.4f}", "test_acc": f"{test_acc:.2f}",
            "epoch_time_sec": f"{epoch_time:.1f}",
        })
        eta_min = epoch_time * (args.epochs - epoch) / 60
        print(f"[{run_name}] epoch {epoch:3d}/{args.epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:5.2f}% | "
              f"test loss {test_loss:.4f} acc {test_acc:5.2f}% | "
              f"{epoch_time:5.1f}s | ~{eta_min:.0f} min left", flush=True)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "args": vars(args)}, ckpt_path)

    print(f"Done. Log: {csv_path}  Checkpoint: {ckpt_path}")


if __name__ == "__main__":   # required on Windows when DataLoader uses workers
    main()
