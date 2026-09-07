"""
Instance-aware patch dataset for the affinity + local-shape-descriptor (LSD)
auxiliary-target prototype (Phase 1, 2D single-slice, dataset_2_ctrl only).

Consumes the raw per-object instance-ID mask patches produced by
../../preprocessing/patch_generation_instance.py (i.e. jser2mask.py's
untouched contour->id assignment, not the collapsed 0/1/2 semantic remap),
and derives on the fly:
  - a semantic mask (0=background, 1=astrocyte, 2=dendrite) for the existing
    CE+Dice loss
  - a short-range affinity target (right-neighbor, down-neighbor "same
    object?" 0/1)
  - an LSD target (mean offset y/x, covariance yy/xx/yx, local size) computed
    directly from the instance-ID mask via Gaussian-weighted moments
"""

import os
from glob import glob

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

N_AFFINITY_CHANNELS = 2
N_LSD_CHANNELS = 6


def instance_ids_to_semantic(instance_mask):
    """dataset_2_ctrl-specific: jser2mask.py always assigns id 1 to
    astrocyte_001 (alphabetically first) and ids 2-6 to the six dendrite
    contours, so id==1 -> class 1, id>1 -> class 2."""
    semantic = np.zeros_like(instance_mask, dtype=np.int64)
    semantic[instance_mask == 1] = 1
    semantic[instance_mask > 1] = 2
    return semantic


def compute_affinities(instance_mask, offsets=((0, 1), (1, 0))):
    """Binary same-object affinity per offset. Pixels are "connected" (1)
    only if both belong to the same nonzero instance ID; background-
    background and cross-object pairs are 0."""
    H, W = instance_mask.shape
    aff = np.zeros((len(offsets), H, W), dtype=np.float32)
    for c, (dy, dx) in enumerate(offsets):
        cur = instance_mask[0:H - dy, 0:W - dx]
        nbr = instance_mask[dy:H, dx:W]
        same = (cur == nbr) & (cur > 0)
        aff[c, 0:H - dy, 0:W - dx] = same.astype(np.float32)
    return aff


def compute_lsd(instance_mask, sigma=40.0):
    """Local shape descriptor per pixel, computed from its own instance ID's
    Gaussian-weighted local moments: offset-to-centroid (y, x), covariance
    (yy, xx, yx), and local size (fraction of the Gaussian window covered by
    the same object). Offsets/covariances are scaled by sigma/sigma**2 to
    keep regression targets near unit scale."""
    H, W = instance_mask.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    lsd = np.zeros((N_LSD_CHANNELS, H, W), dtype=np.float32)
    ids = np.unique(instance_mask)
    ids = ids[ids > 0]
    if ids.size == 0:
        return lsd

    eps = 1e-6
    for obj_id in ids:
        pixel_mask = instance_mask == obj_id
        m = pixel_mask.astype(np.float32)

        count = gaussian_filter(m, sigma, mode="constant")
        inv_count = 1.0 / np.maximum(count, eps)

        mean_y = gaussian_filter(m * yy, sigma, mode="constant") * inv_count
        mean_x = gaussian_filter(m * xx, sigma, mode="constant") * inv_count

        var_y = gaussian_filter(m * yy * yy, sigma, mode="constant") * inv_count - mean_y ** 2
        var_x = gaussian_filter(m * xx * xx, sigma, mode="constant") * inv_count - mean_x ** 2
        cov_yx = gaussian_filter(m * yy * xx, sigma, mode="constant") * inv_count - mean_y * mean_x

        lsd[0][pixel_mask] = (mean_y - yy)[pixel_mask] / sigma
        lsd[1][pixel_mask] = (mean_x - xx)[pixel_mask] / sigma
        lsd[2][pixel_mask] = var_y[pixel_mask] / (sigma ** 2)
        lsd[3][pixel_mask] = var_x[pixel_mask] / (sigma ** 2)
        lsd[4][pixel_mask] = cov_yx[pixel_mask] / (sigma ** 2)
        lsd[5][pixel_mask] = count[pixel_mask]

    return lsd


class InstancePatchDataset(Dataset):

    def __init__(
            self,
            patch_roots,
            transform=None,
            target_size=224,
            pre_zscore=False,
            slice_dirs=None,
            affinity_offsets=((0, 1), (1, 0)),
            lsd_sigma=40.0,
    ):
        self.transform = transform
        self.target_size = target_size
        self.pre_zscore = pre_zscore
        self.affinity_offsets = affinity_offsets
        self.lsd_sigma = lsd_sigma
        self.samples = []

        if isinstance(patch_roots, str):
            patch_roots = [patch_roots]
        patch_roots = list(patch_roots)

        for patch_root in patch_roots:
            if not os.path.isdir(patch_root):
                continue

            all_slices = sorted(glob(os.path.join(patch_root, "*")))
            if slice_dirs is not None:
                allowed = slice_dirs.get(patch_root, set()) if isinstance(slice_dirs, dict) else slice_dirs
                all_slices = [s for s in all_slices if os.path.basename(s) in allowed]

            root_total = root_valid = 0
            for slice_dir in all_slices:
                for patch_dir in sorted(glob(os.path.join(slice_dir, "patch_*"))):
                    root_total += 1
                    img = os.path.join(patch_dir, "image.tif")
                    mask = os.path.join(patch_dir, "mask.tif")
                    if os.path.exists(img) and os.path.exists(mask):
                        self.samples.append((img, mask))
                        root_valid += 1

            if root_total > 0:
                print(f"InstancePatchDataset {os.path.basename(patch_root)} -> "
                      f"valid {root_valid} / total {root_total} "
                      f"(dropped {root_total - root_valid})")

        if len(self.samples) == 0:
            raise ValueError(f"No instance patches found in given patch_roots: {patch_roots}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        img = img.astype(np.float32)
        if not self.pre_zscore and img.max() > 1:
            img /= 255.0
        img = np.stack([img, img, img], axis=-1)
        img = cv2.resize(img, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)

        instance_mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if instance_mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
        instance_mask = cv2.resize(
            instance_mask, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST,
        )

        semantic = instance_ids_to_semantic(instance_mask)
        affinity = compute_affinities(instance_mask, offsets=self.affinity_offsets)
        lsd = compute_lsd(instance_mask, sigma=self.lsd_sigma)

        # get_train_transforms/get_val_transforms (train.py) currently only
        # apply Normalize + ToTensorV2 (no spatial augmentation), so the
        # already-computed affinity/lsd stay registered to `img`. If spatial
        # augmentation is added later, affinity/lsd must be recomputed after
        # (or geometrically transformed alongside) the augmented mask.
        if self.transform:
            augmented = self.transform(image=img, mask=semantic)
            img = augmented["image"]
            semantic = augmented["mask"]

        if not isinstance(semantic, torch.Tensor):
            semantic = torch.from_numpy(semantic).long()
        else:
            semantic = semantic.long()

        affinity_t = torch.from_numpy(affinity).float()
        lsd_t = torch.from_numpy(lsd).float()

        return img, semantic, affinity_t, lsd_t
