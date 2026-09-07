#!/usr/bin/env python
"""Leave-one-out z-interpolation validation -- reusing the already-written
z_interp/ functions (no reimplementation), picked at both a "typical" and a
"worst-case" z-index per dataset using the adjacent-pair Dice already
computed by zstack_gap_analysis.py.

For each picked index i: hide the real slice i, reconstruct it from real
neighbors i-1 and i+1 using both routes, score against the real slice i.
  mask route  -> interpolate_binary_mask(mask[i-1], mask[i+1], t=0.5)
  image route -> interpolate_farneback(img[i-1], img[i+1], t=0.5)

--resolution ds10 (default) loads each dataset's *_stack_ds10.tif once and
indexes into memory -- fast, whole-stack-friendly, but downsampled results
have been shown (see EXPERIMENT_LOG.md) to *reverse* the Farneback-vs-naive-
average verdict relative to full resolution, so treat ds10 numbers as
direction-of-travel, not final.

--resolution full loads only the 3 needed slices per case directly from
<dataset>/images/ and <dataset>/masks/ (never the whole stack -- at full res
that would be tens of GB), matching what compare_interpolation.py does for a
single index. Each case takes ~1-2.5 min depending on dataset size instead of
milliseconds, so this mode also self-renices (os.nice) and caps OpenCV/
BLAS thread counts, since this machine may be running GPU training jobs
that need the CPU cores for dataloader workers at the same time.

Usage (fast, ds10):
    conda run -n astro python leaveoneout_stack_validation.py \\
        --dataset_root /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets \\
        --gap_analysis_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis \\
        --datasets dataset_1_mutant dataset_2_ctrl dataset_3_ctrl dataset_4_mutant \\
        --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_leaveoneout

Usage (slow, full resolution, same picked indices):
    conda run -n astro python leaveoneout_stack_validation.py \\
        --dataset_root /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets \\
        --gap_analysis_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis \\
        --datasets dataset_1_mutant dataset_2_ctrl dataset_3_ctrl dataset_4_mutant \\
        --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_leaveoneout_fullres \\
        --resolution full
"""
import os

# Must happen before numpy/scipy/cv2 are imported -- BLAS/OpenCV thread pools
# are sized at import time. setdefault() so an operator's own env still wins.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from z_interp import interpolate_binary_mask, interpolate_farneback, dice, iou
from z_interp.viz import save_panel


def pick_indices(gap_csv: Path, n_slices: int):
    """Pick one 'typical' (closest to median adjacent-pair Dice) and one
    'worst' (lowest adjacent-pair Dice) interior index, using the pair
    metrics zstack_gap_analysis.py already computed."""
    rows = list(csv.DictReader(open(gap_csv)))
    dices = [(int(r["z_index"]), float(r["dice"])) for r in rows]
    median_dice = float(np.median([d for _, d in dices]))

    def clamp_interior(z):
        return min(max(z, 1), n_slices - 2)

    worst_z, worst_d = min(dices, key=lambda zd: zd[1])
    typical_z, typical_d = min(dices, key=lambda zd: abs(zd[1] - median_dice))
    return {
        "typical": {"index": clamp_interior(typical_z), "adjacent_pair_dice": typical_d},
        "worst": {"index": clamp_interior(worst_z), "adjacent_pair_dice": worst_d},
    }


def load_sorted_slices(directory: Path, pattern: str):
    files = sorted(Path(directory).glob(pattern))
    if not files:
        raise ValueError(f"No slices matching {pattern!r} in {directory}")
    return files


class StackSource:
    """Whole dataset already resident in memory (the ds10 path)."""

    def __init__(self, dataset_dir: Path):
        self.images = tifffile.imread(dataset_dir / "images_stack_ds10.tif")
        self.masks = tifffile.imread(dataset_dir / "masks_stack_ds10.tif")
        if self.images.shape != self.masks.shape:
            raise ValueError(f"images/masks ds10 stack shape mismatch: {self.images.shape} vs {self.masks.shape}")

    @property
    def n_slices(self):
        return self.images.shape[0]

    def triplet(self, index):
        return (self.images[index - 1], self.images[index], self.images[index + 1],
                self.masks[index - 1], self.masks[index], self.masks[index + 1])


class DirectorySource:
    """Full-resolution dataset -- only the 3 files a given case needs are
    ever read, never the whole stack (full res * dozens of slices is tens
    of GB, doesn't fit in RAM alongside a training job)."""

    def __init__(self, dataset_dir: Path, pattern: str):
        self.image_files = load_sorted_slices(dataset_dir / "images", pattern)
        self.mask_files = load_sorted_slices(dataset_dir / "masks", pattern)
        if len(self.image_files) != len(self.mask_files):
            raise ValueError(
                f"images/masks slice count mismatch: {len(self.image_files)} vs {len(self.mask_files)}"
            )

    @property
    def n_slices(self):
        return len(self.image_files)

    def triplet(self, index):
        img_prev = tifffile.imread(self.image_files[index - 1])
        img_true = tifffile.imread(self.image_files[index])
        img_next = tifffile.imread(self.image_files[index + 1])
        m_prev = tifffile.imread(self.mask_files[index - 1])
        m_true = tifffile.imread(self.mask_files[index])
        m_next = tifffile.imread(self.mask_files[index + 1])
        return img_prev, img_true, img_next, m_prev, m_true, m_next


def run_case(source, index, tag, out_dir, dataset_name):
    img_prev, img_true, img_next, m_prev, m_true, m_next = source.triplet(index)

    m_pred = interpolate_binary_mask(m_prev.astype(bool), m_next.astype(bool), t=0.5)
    mask_result = {"dice": dice(m_pred, m_true), "iou": iou(m_pred, m_true)}

    img_pred = interpolate_farneback(img_prev, img_next, t=0.5)
    data_range = float(img_true.max()) - float(img_true.min())
    dr = data_range if data_range > 0 else 1.0
    naive = ((img_prev.astype(np.float32) + img_next.astype(np.float32)) / 2.0).astype(img_true.dtype)
    image_result = {
        "ssim": float(ssim(img_true, img_pred, data_range=dr)),
        "pearson_corr": float(np.corrcoef(img_true.astype(np.float64).ravel(), img_pred.astype(np.float64).ravel())[0, 1]),
        "naive_avg_ssim_baseline": float(ssim(img_true, naive, data_range=dr)),
    }

    suptitle = f"{dataset_name}  |  z-index = {index}  |  {tag}"
    save_panel(
        out_dir / f"{tag}_mask.png",
        [("prev (real)", m_prev), ("true middle (held out)", m_true),
         ("interpolated middle", np.asarray(m_pred)), ("next (real)", m_next)],
        suptitle=suptitle,
    )
    save_panel(
        out_dir / f"{tag}_image.png",
        [("prev (real)", img_prev), ("true middle (held out)", img_true),
         ("Farneback interpolated", img_pred), ("naive avg (no flow)", naive), ("next (real)", img_next)],
        suptitle=suptitle,
    )
    return {"index": index, "mask_route": mask_result, "image_route": image_result}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--gap_analysis_dir", type=Path, required=True,
                         help="Always read from the ds10 gap analysis, even in --resolution full mode, "
                              "since picking indices only needs the whole-stack scan, not full-res pixels")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--resolution", choices=("ds10", "full"), default="ds10",
                         help="ds10: fast, whole stack in memory. full: slow, only 3 files/case read from "
                              "<dataset>/images/ + <dataset>/masks/, self-reniced to be a considerate neighbor "
                              "to any GPU training job sharing this machine.")
    parser.add_argument("--pattern", type=str, default="*.tif", help="Glob pattern, --resolution full only")
    parser.add_argument("--nice", type=int, default=15, help="os.nice() level for --resolution full (higher = lower priority)")
    args = parser.parse_args()

    if args.resolution == "full":
        os.nice(args.nice)

    all_results = {}
    for name in tqdm(args.datasets, desc="datasets"):
        dataset_dir = args.dataset_root / name
        gap_csv = args.gap_analysis_dir / f"{name}_adjacent_pair_metrics.csv"

        if args.resolution == "ds10":
            source = StackSource(dataset_dir)
        else:
            source = DirectorySource(dataset_dir, args.pattern)

        picks = pick_indices(gap_csv, source.n_slices)
        out_dir = args.out_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        dataset_results = {}
        for tag, pick in tqdm(picks.items(), desc=f"{name} cases", leave=False):
            result = run_case(source, pick["index"], tag, out_dir, name)
            result["adjacent_pair_dice_at_pick"] = pick["adjacent_pair_dice"]
            dataset_results[tag] = result

        all_results[name] = dataset_results
        (out_dir / "leaveoneout_metrics.json").write_text(json.dumps(dataset_results, indent=2))
        print(f"\n=== {name} ===")
        print(json.dumps(dataset_results, indent=2))

    (args.out_dir / "all_datasets_leaveoneout.json").write_text(json.dumps(all_results, indent=2))
    print(f"\nWrote panels + metrics to {args.out_dir}")


if __name__ == "__main__":
    main()
