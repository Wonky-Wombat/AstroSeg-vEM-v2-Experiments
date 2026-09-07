#!/usr/bin/env python
"""Leave-one-out validation of z-direction interpolation: mask-domain
(shape-based) vs. image-domain (Farneback optical flow).

For a chosen interior z-index i, both routes are asked to reconstruct the
*real* slice i using only its neighbors i-1 and i+1, and are scored against
the real slice i they were never shown. This directly answers the roadmap
artifact's §6 question ("z 插值到底有没有用") without needing new ground
truth beyond slices the project already has.

Two independent runs:
  --mask_dir   directory of *sorted* mask tif slices (binary or multi-label)
               -> scored with Dice / IoU against the real slice.
  --raw_dir    directory of *sorted* raw grayscale tif slices, same z-order
               -> scored with SSIM / Pearson correlation against the real slice.
Either or both may be given. Use --self_test to sanity-check the code on
synthetic data with no project data available.

Usage (project data, once the dataset is mounted):
    conda run -n astro python compare_interpolation.py \\
        --mask_dir /path/to/dataset_3_ctrl/masks \\
        --raw_dir  /path/to/dataset_3_ctrl/images \\
        --index 42 --out_dir outputs/dataset_3_ctrl_idx42

Usage (no data needed, verifies the implementation):
    conda run -n astro python compare_interpolation.py --self_test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from z_interp import interpolate_binary_mask, interpolate_label_mask, interpolate_farneback, dice, iou
from z_interp.viz import save_panel


def load_sorted_slices(directory: Path, pattern: str):
    files = sorted(Path(directory).glob(pattern))
    if not files:
        raise ValueError(f"No slices matching {pattern!r} in {directory}")
    return files


def run_mask_route(mask_dir: Path, pattern: str, index: int, out_dir: Path) -> dict:
    files = load_sorted_slices(mask_dir, pattern)
    if not (0 < index < len(files) - 1):
        raise ValueError(f"index={index} needs a neighbor on each side (0 < index < {len(files) - 1})")

    with tqdm(total=4, desc="mask route", unit="step") as pbar:
        pbar.set_postfix_str("loading slices")
        m_prev = tifffile.imread(files[index - 1])
        m_true = tifffile.imread(files[index])
        m_next = tifffile.imread(files[index + 1])
        pbar.update(1)

        pbar.set_postfix_str("interpolating")
        is_multilabel = len(np.unique(m_true)) > 2 or len(np.unique(m_prev)) > 2 or len(np.unique(m_next)) > 2
        if is_multilabel:
            m_pred = interpolate_label_mask(m_prev, m_next, t=0.5)
        else:
            m_pred = interpolate_binary_mask(m_prev.astype(bool), m_next.astype(bool), t=0.5)
        pbar.update(1)

        pbar.set_postfix_str("scoring")
        if is_multilabel:
            score_dice = dice(m_pred > 0, m_true > 0)
            score_iou = iou(m_pred > 0, m_true > 0)
            label_agreement = float(np.mean(m_pred[m_true > 0] == m_true[m_true > 0])) if (m_true > 0).any() else float("nan")
        else:
            score_dice = dice(m_pred, m_true)
            score_iou = iou(m_pred, m_true)
            label_agreement = None
        pbar.update(1)

        pbar.set_postfix_str("saving panel")
        save_panel(
            out_dir / "mask_route.png",
            [
                ("prev (real)", m_prev),
                ("true middle (held out)", m_true),
                ("interpolated middle", np.asarray(m_pred)),
                ("next (real)", m_next),
            ],
            suptitle=f"{mask_dir.parent.name}  |  z-index = {index}  |  {files[index].name}",
        )
        pbar.update(1)

    result = {"route": "mask_domain", "multilabel": is_multilabel, "dice": score_dice, "iou": score_iou}
    if label_agreement is not None:
        result["label_agreement_on_true_fg"] = label_agreement
    return result


def run_image_route(raw_dir: Path, pattern: str, index: int, out_dir: Path) -> dict:
    files = load_sorted_slices(raw_dir, pattern)
    if not (0 < index < len(files) - 1):
        raise ValueError(f"index={index} needs a neighbor on each side (0 < index < {len(files) - 1})")

    with tqdm(total=4, desc="image route", unit="step") as pbar:
        pbar.set_postfix_str("loading slices")
        img_prev = tifffile.imread(files[index - 1])
        img_true = tifffile.imread(files[index])
        img_next = tifffile.imread(files[index + 1])
        pbar.update(1)

        pbar.set_postfix_str("Farneback interpolating")
        img_pred = interpolate_farneback(img_prev, img_next, t=0.5)
        pbar.update(1)

        pbar.set_postfix_str("scoring")
        data_range = float(img_true.max()) - float(img_true.min())
        score_ssim = ssim(img_true, img_pred, data_range=data_range if data_range > 0 else 1.0)
        score_corr = float(np.corrcoef(img_true.astype(np.float64).ravel(), img_pred.astype(np.float64).ravel())[0, 1])
        # Naive baseline: what if we just averaged the two neighbors with no flow at all?
        naive = ((img_prev.astype(np.float32) + img_next.astype(np.float32)) / 2.0).astype(img_true.dtype)
        naive_ssim = ssim(img_true, naive, data_range=data_range if data_range > 0 else 1.0)
        pbar.update(1)

        pbar.set_postfix_str("saving panel")
        save_panel(
            out_dir / "image_route.png",
            [
                ("prev (real)", img_prev),
                ("true middle (held out)", img_true),
                ("Farneback interpolated", img_pred),
                ("naive avg (no flow)", naive),
                ("next (real)", img_next),
            ],
            suptitle=f"{raw_dir.parent.name}  |  z-index = {index}  |  {files[index].name}",
        )
        pbar.update(1)

    return {
        "route": "image_domain_farneback",
        "ssim": score_ssim,
        "pearson_corr": score_corr,
        "naive_avg_ssim_baseline": naive_ssim,
    }


def self_test(out_dir: Path):
    """Synthetic sanity check: no project data required.

    Builds a small moving/growing disk across 3 synthetic z-slices so both
    routes have a real interior slice to reconstruct and score against.
    """
    rng = np.random.default_rng(0)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]

    def disk(cx, cy, r):
        return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2

    mask_prev = disk(50, 64, 20)
    mask_true = disk(60, 64, 24)
    mask_next = disk(70, 64, 28)

    base = rng.normal(loc=120, scale=8, size=(h, w))

    def render(mask):
        img = base.copy()
        img[mask] += 60
        return np.clip(img, 0, 255).astype(np.uint8)

    img_prev, img_true, img_next = render(mask_prev), render(mask_true), render(mask_next)

    mask_pred = interpolate_binary_mask(mask_prev, mask_next, t=0.5)
    img_pred = interpolate_farneback(img_prev, img_next, t=0.5)

    result = {
        "mask_domain": {"dice": dice(mask_pred, mask_true), "iou": iou(mask_pred, mask_true)},
        "image_domain_farneback": {
            "ssim": float(ssim(img_true, img_pred, data_range=255)),
            "pearson_corr": float(np.corrcoef(img_true.ravel().astype(np.float64), img_pred.ravel().astype(np.float64))[0, 1]),
        },
    }
    save_panel(
        out_dir / "self_test_mask.png",
        [("prev", mask_prev), ("true", mask_true), ("interpolated", mask_pred), ("next", mask_next)],
    )
    save_panel(
        out_dir / "self_test_image.png",
        [("prev", img_prev), ("true", img_true), ("interpolated", img_pred), ("next", img_next)],
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mask_dir", type=Path, default=None, help="Directory of sorted mask tif slices")
    parser.add_argument("--raw_dir", type=Path, default=None, help="Directory of sorted raw grayscale tif slices")
    parser.add_argument("--pattern", type=str, default="*.tif", help="Glob pattern for slices in mask_dir/raw_dir")
    parser.add_argument("--index", type=int, default=None, help="z-index to hold out and reconstruct (must have a neighbor on each side)")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/run"), help="Where to write comparison panels + metrics.json")
    parser.add_argument("--self_test", action="store_true", help="Run on synthetic data only, ignore --mask_dir/--raw_dir")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.self_test:
        results["self_test"] = self_test(args.out_dir)
    else:
        if args.mask_dir is None and args.raw_dir is None:
            parser.error("Provide --mask_dir and/or --raw_dir, or pass --self_test")
        if args.index is None:
            parser.error("--index is required unless --self_test is set")
        if args.mask_dir is not None:
            results["mask_route"] = run_mask_route(args.mask_dir, args.pattern, args.index, args.out_dir)
        if args.raw_dir is not None:
            results["image_route"] = run_image_route(args.raw_dir, args.pattern, args.index, args.out_dir)

    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nWrote panels + metrics to {args.out_dir}")


if __name__ == "__main__":
    main()
