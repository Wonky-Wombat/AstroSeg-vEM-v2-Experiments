"""
Histogram matching for stitching consistency — CPU optimized
- vectorized CDF mapping (no per-pixel loop)
- multiprocessing (auto worker count via psutil or cpu_count)
- shared reference CDF across workers
"""

import os
import argparse
import numpy as np
from glob import glob
from tifffile import imread, imwrite
from multiprocessing import Pool, cpu_count
from functools import partial

try:
    import psutil
    def _n_workers(requested: int | None) -> int:
        if requested:
            return requested
        phys = psutil.cpu_count(logical=False) or cpu_count()
        return max(1, phys - 1)
except ImportError:
    def _n_workers(requested):
        return requested or max(1, cpu_count() - 1)


# ── CDF helpers ──────────────────────────────────────────────────────────────

def compute_cdf(img: np.ndarray, bins: int = 1024):
    """Return (cdf, bin_edges). cdf is normalized to [0, 1]."""
    hist, bin_edges = np.histogram(img.flatten(), bins=bins, density=True)
    cdf = np.cumsum(hist * np.diff(bin_edges))   # proper density → probability
    cdf /= cdf[-1]                                # guard against float drift
    return cdf, bin_edges


def compute_reference_cdf(tiffs: list[str], bins: int = 1024):
    """Mean CDF over all tiff paths."""
    cdfs = []
    for path in tiffs:
        img = imread(path)
        cdf, _ = compute_cdf(img, bins)
        cdfs.append(cdf)
    return np.mean(cdfs, axis=0)


# ── Core matching (vectorized) ────────────────────────────────────────────────

def match_cdf_vectorized(img: np.ndarray,
                         ref_cdf: np.ndarray,
                         bin_edges: np.ndarray) -> np.ndarray:
    """
    Vectorized histogram matching.
    bin_edges has length bins+1; centers = bin_edges[:-1].
    """
    src_cdf, src_edges = compute_cdf(img, len(ref_cdf))

    # For each source CDF value, find the bin in the reference CDF
    # then map back to pixel value via ref bin_edges
    mapping = np.interp(src_cdf, ref_cdf, bin_edges[:-1])

    # Map each pixel: find its source bin, then look up the mapping
    # np.searchsorted on sorted src_edges → O(n log k) but fully vectorized
    flat = img.flatten()
    idx = np.searchsorted(src_edges[:-1], flat, side='right') - 1
    np.clip(idx, 0, len(mapping) - 1, out=idx)

    return mapping[idx].reshape(img.shape).astype(img.dtype)


# ── Worker (top-level for pickling) ──────────────────────────────────────────

def _process_one(path: str,
                 output_dir: str,
                 ref_cdf: np.ndarray,
                 bin_edges: np.ndarray) -> str:
    img = imread(path)
    out = match_cdf_vectorized(img, ref_cdf, bin_edges)
    fname = os.path.basename(path)
    imwrite(os.path.join(output_dir, fname), out)
    return fname


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    os.makedirs(args.output, exist_ok=True)

    tiffs = sorted(glob(os.path.join(args.input, "*.tif")) +
                   glob(os.path.join(args.input, "*.tiff")))

    if not tiffs:
        print("[ERROR] tiff 없음")
        return

    # ── Step 1: reference CDF ──
    if args.ref:
        print(f"[1/2] reference CDF 계산 중... ({args.ref})")
        ref_img = imread(args.ref)
        ref_cdf, bin_edges = compute_cdf(ref_img, args.bins)
    else:
        print("[1/2] reference CDF 계산 중... (mean)")
        # compute bin_edges from first image (consistent range)
        first = imread(tiffs[0])
        _, bin_edges = np.histogram(first.flatten(), bins=args.bins, density=True)
        ref_cdf = compute_reference_cdf(tiffs, args.bins)

    # ── Step 2: parallel matching ──
    n_workers = _n_workers(args.workers)
    print(f"[2/2] histogram matching 적용 중... (workers={n_workers})")

    worker_fn = partial(_process_one,
                        output_dir=args.output,
                        ref_cdf=ref_cdf,
                        bin_edges=bin_edges)

    with Pool(processes=n_workers) as pool:
        for i, fname in enumerate(pool.imap_unordered(worker_fn, tiffs), 1):
            print(f"  [{i}/{len(tiffs)}] {fname} done")

    print(f"\n완료 → {args.output}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Histogram matching — CPU optimized"
    )
    parser.add_argument("--input",   required=True,  help="입력 tiff 폴더")
    parser.add_argument("--output",  required=True,  help="출력 폴더")
    parser.add_argument("--bins",    type=int, default=1024)
    parser.add_argument("--ref",     default=None,   help="reference tiff 경로")
    parser.add_argument("--workers", type=int, default=None,
                        help="병렬 워커 수 (기본: physical cores - 1)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
