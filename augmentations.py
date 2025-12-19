import random
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SmokeOverlay(A.ImageOnlyTransform):

    def __init__(self, alpha_range=(0.08, 0.35), blur_range=(25, 85), p=0.2):
        super().__init__(p=p)
        self.alpha_range = alpha_range
        self.blur_range = blur_range

    def apply(self, img, **params):
        h, w = img.shape[:2]

        noise = np.random.rand(h, w).astype(np.float32)

        k = random.randint(self.blur_range[0], self.blur_range[1])
        if k % 2 == 0:
            k += 1
        smoke = cv2.GaussianBlur(noise, (k, k), 0)

        smoke = (smoke - smoke.min()) / (smoke.max() - smoke.min() + 1e-6)

        smoke = smoke ** random.uniform(1.2, 2.2)

        alpha = random.uniform(*self.alpha_range)

        smoke_rgb = np.repeat(smoke[:, :, None], 3, axis=2)
        out = img.astype(np.float32) / 255.0
        out = out * (1.0 - alpha * smoke_rgb) + (alpha * smoke_rgb) * 1.0  
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return out


class GlareSpots(A.ImageOnlyTransform):

    def __init__(self, n_spots_range=(1, 4), alpha_range=(0.08, 0.25), radius_range=(10, 80), p=0.15):
        super().__init__(p=p)
        self.n_spots_range = n_spots_range
        self.alpha_range = alpha_range
        self.radius_range = radius_range

    def apply(self, img, **params):
        h, w = img.shape[:2]
        overlay = np.zeros((h, w), dtype=np.float32)

        n = random.randint(*self.n_spots_range)
        for _ in range(n):
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            rx = random.randint(self.radius_range[0], self.radius_range[1])
            ry = random.randint(self.radius_range[0], self.radius_range[1])
            angle = random.uniform(0, 180)
            cv2.ellipse(overlay, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)

        k = random.choice([21, 31, 41, 51])
        overlay = cv2.GaussianBlur(overlay, (k, k), 0)
        overlay = (overlay - overlay.min()) / (overlay.max() - overlay.min() + 1e-6)

        alpha = random.uniform(*self.alpha_range)
        out = img.astype(np.float32) / 255.0
        overlay_rgb = np.repeat(overlay[:, :, None], 3, axis=2)

        out = np.clip(out + alpha * overlay_rgb, 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)


def build_train_transform(img_size=512):
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size, interpolation=cv2.INTER_LINEAR, p=1.0),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_CONSTANT,
                p=1.0,
            ),
            A.RandomCrop(height=img_size, width=img_size, p=1.0),

            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.10,
                rotate_limit=10,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.5,
            ),
            A.Perspective(
                scale=(0.02, 0.06),
                keep_size=True,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.15,
            ),

            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.20, contrast_limit=0.20, p=1.0),
                    A.RandomGamma(gamma_limit=(80, 120), p=1.0),
                    A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=12, val_shift_limit=10, p=1.0),
                ],
                p=0.6,
            ),

            A.OneOf(
                [
                    A.MotionBlur(blur_limit=7, p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                ],
                p=0.25,
            ),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.01, 0.03), p=1.0),
                    A.ImageCompression(quality_range=(30, 85), p=1.0),
                ],
                p=0.25,
            ),

            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(img_size // 8, img_size // 8),
                hole_width_range=(img_size // 8, img_size // 8),
                fill=0,
                p=0.15,
            ),

            SmokeOverlay(p=0.20),
            GlareSpots(p=0.15),

            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def build_train_transform_clean(img_size=512):
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size, interpolation=cv2.INTER_LINEAR, p=1.0),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_CONSTANT,
                p=1.0,
            ),
            A.RandomCrop(height=img_size, width=img_size, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.10,
                rotate_limit=10,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.5,
            ),
            A.Perspective(
                scale=(0.02, 0.06),
                keep_size=True,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.15,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.20, contrast_limit=0.20, p=1.0),
                    A.RandomGamma(gamma_limit=(80, 120), p=1.0),
                    A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=12, val_shift_limit=10, p=1.0),
                ],
                p=0.6,
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def build_val_transform(img_size=512):
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size, interpolation=cv2.INTER_LINEAR, p=1.0),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_CONSTANT,
                p=1.0,
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
