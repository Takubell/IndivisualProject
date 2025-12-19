from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    """
    Loader for datasets/<frames-*> and datasets/<labels-*> with matching filenames.
    Structure:
      datasets/
        frames-train/frame000.png
        labels-train/frame000.png
    """

    def __init__(
        self,
        root="datasets",
        split=None,
        frames_dir=None,
        labels_dir=None,
        transform=None,
        return_path=False,
        color2id=None,
        image_paths=None,
        keep_ids=None,
        merge_to_one=None,
    ):
        self.root = Path(root)
        if split is not None:
            self.frames_dir = self.root / f"frames-{split}"
            self.labels_dir = self.root / f"labels-{split}"
        else:
            if frames_dir is None or labels_dir is None:
                raise ValueError("Provide split or both frames_dir and labels_dir.")
            self.frames_dir = self.root / frames_dir
            self.labels_dir = self.root / labels_dir
        self.transform = transform
        self.return_path = return_path
        self.color2id = color2id
        self.keep_ids = set(keep_ids) if keep_ids is not None else None
        self.merge_to_one = set(merge_to_one) if merge_to_one is not None else None

        if image_paths is None:
            self.image_paths = sorted(self.frames_dir.glob("*.png"))
        else:
            self.image_paths = [Path(p) for p in image_paths]
        if not self.image_paths:
            raise ValueError(f"No PNG frames found in {self.frames_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask_path = self.labels_dir / image_path.name
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
        if self.color2id is not None:
            if mask.ndim == 2:
                mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            else:
                if mask.shape[2] == 4:
                    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGRA2RGB)
                else:
                    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

            label = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
            for rgb, cid in self.color2id.items():
                match = np.all(mask_rgb == np.array(rgb, dtype=np.uint8), axis=-1)
                label[match] = cid
            mask = label
        else:
            if mask.ndim == 3:
                if mask.shape[2] == 4:
                    mask = cv2.cvtColor(mask, cv2.COLOR_BGRA2GRAY)
                else:
                    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        if self.keep_ids is not None:
            keep = np.isin(mask, list(self.keep_ids))
            mask = np.where(keep, mask, 0).astype(mask.dtype)
        if self.merge_to_one is not None:
            merge = np.isin(mask, list(self.merge_to_one))
            mask = np.where(merge, 1, mask).astype(mask.dtype)

        if self.transform:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]

        if self.return_path:
            return image, mask, str(image_path)
        return image, mask
