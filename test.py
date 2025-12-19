import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from augmentations import build_val_transform
from dataset import SegmentationDataset
from train import UNet, compute_iou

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


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.long().to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        preds = logits.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        total_iou += compute_iou(preds, masks, num_classes) * images.size(0)
    n = len(loader.dataset)
    return total_loss / n, total_iou / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--split", default="test")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ckpt", default="checkpoints/run_clean01/best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    ds = SegmentationDataset(
        root=args.root,
        split=args.split,
        transform=build_val_transform(args.img_size),
        color2id=COLOR2ID,
        keep_ids=(1, 2, 3),
        merge_to_one=(2, 3),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = UNet(n_channels=3, n_classes=args.num_classes).to(device)
    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint["model"])

    criterion = nn.CrossEntropyLoss()
    loss, miou = evaluate(model, loader, criterion, device, args.num_classes)
    print(f"test loss {loss:.4f} | test mIoU {miou:.4f}")


if __name__ == "__main__":
    main()
