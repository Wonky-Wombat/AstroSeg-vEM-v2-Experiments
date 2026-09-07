"""Mask-domain z-interpolation (shape-based interpolation, Raya & Udupa 1990).

Interpolates a segmentation mask between two real slices by linearly blending
their signed distance fields and re-thresholding, rather than blending raw
label values. This is the "mask 域" route in the roadmap artifact's z 方向插值
section: cheap, training-free, and matches the sparse-section labeling
workflow already used for this project's masks.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm


def _signed_distance(binary_mask: np.ndarray, desc: str = "signed distance") -> np.ndarray:
    """Positive inside the mask, negative outside, zero at the boundary."""
    binary_mask = binary_mask.astype(bool)
    steps = tqdm(("inside", "outside"), desc=desc, leave=False)
    for side in steps:
        if side == "inside":
            inside = distance_transform_edt(binary_mask)
        else:
            outside = distance_transform_edt(~binary_mask)
    return inside - outside


def interpolate_binary_mask(mask0: np.ndarray, mask1: np.ndarray, t: float) -> np.ndarray:
    """Interpolate a single binary mask at position t in (0, 1) between mask0 and mask1."""
    if mask0.shape != mask1.shape:
        raise ValueError(f"shape mismatch: {mask0.shape} vs {mask1.shape}")
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t must be in [0, 1], got {t}")

    sdf0 = _signed_distance(mask0, desc="prev slice signed distance")
    sdf1 = _signed_distance(mask1, desc="next slice signed distance")
    sdf_t = (1.0 - t) * sdf0 + t * sdf1
    return sdf_t > 0.0


def interpolate_label_mask(label0: np.ndarray, label1: np.ndarray, t: float) -> np.ndarray:
    """Interpolate a multi-label mask by letting each label's signed distance
    field compete for every voxel (background competes at a constant score of 0).

    Generalizes interpolate_binary_mask to instance/multi-label masks so labels
    that touch or are close together don't get merged by a naive round-then-OR.
    """
    if label0.shape != label1.shape:
        raise ValueError(f"shape mismatch: {label0.shape} vs {label1.shape}")
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t must be in [0, 1], got {t}")

    labels = sorted(set(np.unique(label0).tolist()) | set(np.unique(label1).tolist()) - {0})
    if not labels:
        return np.zeros_like(label0)

    best_score = np.zeros(label0.shape, dtype=np.float32)  # background baseline
    best_label = np.zeros(label0.shape, dtype=label0.dtype)

    for lbl in tqdm(labels, desc="interpolating labels"):
        sdf0 = _signed_distance(label0 == lbl, desc=f"label {lbl} prev")
        sdf1 = _signed_distance(label1 == lbl, desc=f"label {lbl} next")
        score = (1.0 - t) * sdf0 + t * sdf1
        take = score > best_score
        best_score = np.where(take, score, best_score)
        best_label = np.where(take, lbl, best_label)

    return best_label
