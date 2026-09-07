#!/usr/bin/env python
"""How different are two *real*, adjacent z-slices, actually?

Before trusting any interpolation method, check the thing it's implicitly
assuming: that consecutive real slices are similar enough for "the middle
must look roughly like an average of its neighbors" to be a reasonable
guess. This script measures that directly across every adjacent pair in a
dataset's full z-stack (not just one spot-checked index), using the
project's own downsampled stacks (images_stack_ds10.tif / masks_stack_ds10.tif)
so it runs at whole-stack speed instead of full-resolution speed.

Metrics per adjacent pair (i, i+1):
  mask route  -> Dice, IoU (shape overlap: 1.0 = identical, 0.0 = no overlap)
              -> centroid shift in downsampled px (how far the blob moved)
              -> area change ratio |A(i+1)-A(i)| / A(i) (how much it grew/shrank)
  image route -> SSIM, Pearson correlation (pixel-level similarity)
              -> mean Farneback flow magnitude in downsampled px (how far
                 things actually moved -- the quantity that determines
                 whether "assume roughly constant velocity between
                 neighbors" is a safe assumption for optical-flow interpolation)

Usage:
    conda run -n astro python zstack_gap_analysis.py \\
        --dataset_root /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets \\
        --datasets dataset_1_mutant dataset_2_ctrl dataset_3_ctrl dataset_4_mutant \\
        --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from z_interp import dice, iou, DEFAULT_FLOW_PARAMS


def centroid(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def analyze_dataset(dataset_dir: Path, out_dir: Path) -> dict:
    img_stack_path = dataset_dir / "images_stack_ds10.tif"
    mask_stack_path = dataset_dir / "masks_stack_ds10.tif"
    if not img_stack_path.exists() or not mask_stack_path.exists():
        raise FileNotFoundError(f"Expected {img_stack_path} and {mask_stack_path}")

    images = tifffile.imread(img_stack_path)
    masks = tifffile.imread(mask_stack_path)
    if images.shape != masks.shape:
        raise ValueError(f"images/masks stack shape mismatch: {images.shape} vs {masks.shape}")

    n_slices = images.shape[0]
    rows = []
    for i in tqdm(range(n_slices - 1), desc=f"{dataset_dir.name} adjacent pairs", unit="pair"):
        img0, img1 = images[i], images[i + 1]
        m0, m1 = masks[i], masks[i + 1]

        row = {
            "z_index": i,
            "dice": dice(m0, m1),
            "iou": iou(m0, m1),
        }

        c0, c1 = centroid(m0), centroid(m1)
        if c0 is not None and c1 is not None:
            row["centroid_shift_px"] = float(np.hypot(c1[0] - c0[0], c1[1] - c0[1]))
        else:
            row["centroid_shift_px"] = None

        a0, a1 = float(m0.sum()), float(m1.sum())
        row["area_change_ratio"] = abs(a1 - a0) / a0 if a0 > 0 else None

        data_range = float(max(img0.max(), img1.max()) - min(img0.min(), img1.min()))
        row["image_ssim"] = float(ssim(img0, img1, data_range=data_range if data_range > 0 else 1.0))
        row["image_pearson_corr"] = float(
            np.corrcoef(img0.astype(np.float64).ravel(), img1.astype(np.float64).ravel())[0, 1]
        )

        flow = cv2.calcOpticalFlowFarneback(img0, img1, None, **DEFAULT_FLOW_PARAMS)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        row["mean_flow_mag_px"] = float(mag.mean())
        row["p95_flow_mag_px"] = float(np.percentile(mag, 95))

        rows.append(row)

    def summarize(key):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            return None
        return {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals))}

    summary = {
        "n_slices": n_slices,
        "n_adjacent_pairs": len(rows),
        "dice": summarize("dice"),
        "iou": summarize("iou"),
        "centroid_shift_px": summarize("centroid_shift_px"),
        "area_change_ratio": summarize("area_change_ratio"),
        "image_ssim": summarize("image_ssim"),
        "image_pearson_corr": summarize("image_pearson_corr"),
        "mean_flow_mag_px": summarize("mean_flow_mag_px"),
        "p95_flow_mag_px": summarize("p95_flow_mag_px"),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{dataset_dir.name}_adjacent_pair_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_path = out_dir / f"{dataset_dir.name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    all_summaries = {}
    for name in args.datasets:
        summary = analyze_dataset(args.dataset_root / name, args.out_dir)
        all_summaries[name] = summary
        print(f"\n=== {name} ===")
        print(json.dumps(summary, indent=2))

    (args.out_dir / "all_datasets_summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\nWrote per-pair CSVs + summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
