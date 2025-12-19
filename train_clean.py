import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from augmentations import build_train_transform_clean, build_val_transform
from dataset import SegmentationDataset
from train import UNet, compute_iou, train_one_epoch, evaluate, set_seed

COLOR2ID = {
    (0, 0, 0): 0,
    (0, 255, 0): 1,
    (0, 255, 255): 2,
    (125, 255, 12): 3,
    (255, 55, 0): 4,
    (24, 55, 125): 5,
    (187, 155, 25): 6,
    (0, 255, 125): 7,
    (255, 255, 125): 8,
    (123, 15, 175): 9,
    (124, 155, 5): 10,
    (12, 255, 141): 11,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Install a CUDA-enabled PyTorch or run with --allow-cpu.")
    device = torch.device("cuda")
    print(f"device: {device}")

    train_ds = SegmentationDataset(
        root=args.root,
        split="train",
        transform=build_train_transform_clean(args.img_size),
        color2id=COLOR2ID,
        keep_ids=(1, 2, 3),
        merge_to_one=(2, 3),
    )
    val_ds = SegmentationDataset(
        root=args.root,
        split="val",
        transform=build_val_transform(args.img_size),
        color2id=COLOR2ID,
        keep_ids=(1, 2, 3),
        merge_to_one=(2, 3),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = UNet(n_channels=3, n_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    run_name = "run_clean01"
    ckpt_dir = os.path.join("checkpoints", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    best_val = float("inf")

    epoch_times = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_iou = evaluate(model, val_loader, criterion, device, args.num_classes)
        elapsed = time.time() - start
        epoch_times.append(elapsed)
        avg_epoch = sum(epoch_times) / len(epoch_times)
        remaining = avg_epoch * (args.epochs - epoch)
        print(
            f"epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"val mIoU {val_iou:.4f} | epoch {elapsed:.1f}s | ETA {remaining/60:.1f}m"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch}, os.path.join(ckpt_dir, "best.pt"))

    torch.save({"model": model.state_dict(), "epoch": args.epochs}, os.path.join(ckpt_dir, "last.pt"))


if __name__ == "__main__":
    main()
