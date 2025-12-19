import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from augmentations import build_val_transform
from train import UNet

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

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def map_colors_to_ids(mask_bgr):
    if mask_bgr.ndim == 2:
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_GRAY2RGB)
    else:
        if mask_bgr.shape[2] == 4:
            mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGRA2RGB)
        else:
            mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)

    label = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
    for rgb, cid in COLOR2ID.items():
        match = np.all(mask_rgb == np.array(rgb, dtype=np.uint8), axis=-1)
        label[match] = cid
    return label


def keep_and_merge(mask, keep_ids=(1, 2, 3), merge_to_one=(2, 3)):
    keep = np.isin(mask, list(keep_ids))
    mask = np.where(keep, mask, 0).astype(mask.dtype)
    merge = np.isin(mask, list(merge_to_one))
    return np.where(merge, 1, mask).astype(mask.dtype)


def denormalize_image(tensor_chw):
    img = tensor_chw.cpu().numpy().transpose(1, 2, 0)
    img = (img * STD + MEAN) * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def colorize_mask(mask, color=(255, 0, 0)):
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    out[mask == 1] = color
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--split", default="test")
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--ckpt", default="checkpoints/run_clean01/best.pt")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    frames_dir = Path(args.root) / f"frames-{args.split}"
    labels_dir = Path(args.root) / f"labels-{args.split}"
    image_paths = sorted(frames_dir.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No PNG frames found in {frames_dir}")

    image_path = image_paths[args.idx]
    mask_path = labels_dir / image_path.name

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        raise FileNotFoundError(f"Failed to read mask: {mask_path}")

    mask = map_colors_to_ids(mask_raw)
    mask = keep_and_merge(mask)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    transform = build_val_transform(args.img_size)
    out = transform(image=image_rgb, mask=mask)
    image_t = out["image"]
    mask_t = out["mask"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(n_channels=3, n_classes=2).to(device)
    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    with torch.no_grad():
        logits = model(image_t.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    base = denormalize_image(image_t)
    gt_overlay = colorize_mask(mask_t.cpu().numpy(), color=(0, 255, 0))
    pred_overlay = colorize_mask(pred, color=(255, 0, 0))

    blended = base.copy()
    blended = cv2.addWeighted(blended, 1.0, gt_overlay, 0.4, 0)
    blended = cv2.addWeighted(blended, 1.0, pred_overlay, 0.4, 0)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_path.stem}_c_vis.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
