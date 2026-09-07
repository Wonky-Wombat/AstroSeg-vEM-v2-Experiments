"""Image-domain z-interpolation via classic dense optical flow (cv2 Farneback).

Interpolates a middle slice's raw EM grayscale image from its two real
neighbors, ahead of segmentation -- the "图像域" route in the roadmap
artifact's z 方向插值 section. Bidirectional warp + blend (rather than a
single forward warp) to reduce disocclusion artifacts near cell boundaries.
"""
import cv2
import numpy as np
from tqdm import tqdm

# Keep OpenCV's internal thread pool small -- this experiment shares the
# machine with GPU training jobs that need CPU cores for dataloader workers.
cv2.setNumThreads(2)

DEFAULT_FLOW_PARAMS = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
    flags=0,
)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Farneback expects 8-bit single-channel input regardless of source dtype."""
    img = img.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi <= lo:
        return np.zeros(img.shape, dtype=np.uint8)
    return ((img - lo) / (hi - lo) * 255.0).astype(np.uint8)


def interpolate_farneback(img0: np.ndarray, img1: np.ndarray, t: float,
                           flow_params: dict | None = None) -> np.ndarray:
    """Interpolate a grayscale slice at position t in (0, 1) between img0 and img1.

    Computes flow both ways (img0->img1 and img1->img0), warps each source
    slice by its scaled flow toward t, and cross-dissolves the two warps.
    """
    if img0.shape != img1.shape:
        raise ValueError(f"shape mismatch: {img0.shape} vs {img1.shape}")
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t must be in [0, 1], got {t}")

    params = dict(DEFAULT_FLOW_PARAMS)
    if flow_params:
        params.update(flow_params)

    u0 = _to_uint8(img0)
    u1 = _to_uint8(img1)

    with tqdm(total=3, desc="Farneback interpolation", leave=False) as pbar:
        pbar.set_postfix_str("forward flow")
        flow_fwd = cv2.calcOpticalFlowFarneback(u0, u1, None, **params)
        pbar.update(1)

        pbar.set_postfix_str("backward flow")
        flow_bwd = cv2.calcOpticalFlowFarneback(u1, u0, None, **params)
        pbar.update(1)

        pbar.set_postfix_str("warp + blend")
        h, w = img0.shape
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

        map_x_fwd = grid_x + t * flow_fwd[..., 0]
        map_y_fwd = grid_y + t * flow_fwd[..., 1]
        warped0 = cv2.remap(img0.astype(np.float32), map_x_fwd, map_y_fwd, cv2.INTER_LINEAR)

        map_x_bwd = grid_x + (1.0 - t) * flow_bwd[..., 0]
        map_y_bwd = grid_y + (1.0 - t) * flow_bwd[..., 1]
        warped1 = cv2.remap(img1.astype(np.float32), map_x_bwd, map_y_bwd, cv2.INTER_LINEAR)

        blended = (1.0 - t) * warped0 + t * warped1
        pbar.update(1)

    return blended.astype(img0.dtype)
