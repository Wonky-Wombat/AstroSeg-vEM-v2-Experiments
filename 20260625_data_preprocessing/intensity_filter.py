"""
Intensity threshold filtering: pixels below threshold are set to 0.

Per-dataset thresholds are determined by Otsu's method on the intensity histograms.
Filtered images are saved to {dataset}/images/filtered_t{threshold}/.

Usage:
    python intensity_filter.py                        # run all datasets with Otsu thresholds
    python intensity_filter.py --dataset dataset_2_ctrl
    python intensity_filter.py --threshold 160        # override threshold for all datasets
    python intensity_filter.py --preview              # preview on first slice
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from tqdm import tqdm

BASE = Path("/home/joeylr/datasets")

# Otsu thresholds from intensity_histogram.py — update dataset_1 once histogram rerun completes
DATASETS = {
    "dataset_1_mutant": {"threshold": 148},
    "dataset_2_ctrl":   {"threshold": 166},
    "dataset_3_ctrl":   {"threshold": 174},
    "dataset_4_mutant": {"threshold": 144},
}


def apply_filter(img: np.ndarray, threshold: int) -> np.ndarray:
    out = img.copy()
    out[out < threshold] = 0
    return out


def apply_binary(img: np.ndarray, threshold: int) -> np.ndarray:
    out = np.zeros_like(img)
    out[img >= threshold] = 255
    return out


def preview(ds_name, threshold):
    image_dir = BASE / ds_name / "images"
    mask_dir  = BASE / ds_name / "masks"
    img_path  = sorted(image_dir.glob("*.tif"))[0]
    msk_path  = sorted(mask_dir.glob("*.tif"))[0]

    img = tifffile.imread(str(img_path))
    msk = tifffile.imread(str(msk_path))
    ds  = 8
    img_d = img[::ds, ::ds]
    msk_d = msk[::ds, ::ds]

    def overlay(ax, image, mask):
        img_n = (image.astype(float) - image.min()) / (image.max() - image.min() + 1e-8)
        ax.imshow(img_n, cmap="gray")
        rgba = np.zeros((*mask.shape, 4), dtype=float)
        for lbl in np.unique(mask):
            if lbl == 0:
                continue
            rgba[mask == lbl] = (0.2, 0.6, 1.0, 0.6)
        ax.imshow(rgba)
        ax.axis("off")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(f"{ds_name}  |  Otsu threshold = {threshold}", fontsize=11)

    axes[0, 0].imshow(img_d, cmap="gray"); axes[0, 0].set_title("original"); axes[0, 0].axis("off")
    overlay(axes[1, 0], img_d, msk_d); axes[1, 0].set_title("original + mask")

    filtered = apply_filter(img_d, threshold)
    axes[0, 1].imshow(filtered, cmap="gray"); axes[0, 1].set_title(f"filtered (t={threshold})"); axes[0, 1].axis("off")
    overlay(axes[1, 1], filtered, msk_d); axes[1, 1].set_title(f"filtered + mask")

    plt.tight_layout()
    out = Path(f"/home/joeylr/AstroSeg-vEM-v2-Experiments/2026060625_data_preprocessing/vis_out/filter_preview_{ds_name}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


def run_filter(ds_name, threshold):
    image_dir  = BASE / ds_name / "images"
    out_dir    = BASE / ds_name / f"images_filtered_th_{threshold}"
    out_bin    = BASE / ds_name / f"images_binary_th_{threshold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin.mkdir(parents=True, exist_ok=True)

    tifs = sorted(image_dir.glob("*.tif"))
    print(f"  {len(tifs)} images  threshold={threshold}")
    print(f"  filtered → {out_dir}")
    print(f"  binary   → {out_bin}")

    t0 = time.time()
    for fpath in tqdm(tifs, desc=ds_name, leave=False):
        img = tifffile.imread(str(fpath))
        tifffile.imwrite(str(out_dir / fpath.name), apply_filter(img, threshold))
        tifffile.imwrite(str(out_bin / fpath.name), apply_binary(img, threshold))

    print(f"  done in {time.time()-t0:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, default=None,
                        help="Override Otsu threshold for all datasets")
    parser.add_argument("--preview", action="store_true",
                        help="Preview filtered first slice per dataset, do not write files")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), default=None,
                        help="Single dataset (default: all)")
    args = parser.parse_args()

    datasets = {args.dataset: DATASETS[args.dataset]} if args.dataset else DATASETS

    for ds_name, meta in datasets.items():
        thresh = args.threshold if args.threshold is not None else meta["threshold"]
        if thresh is None:
            print(f"\n=== {ds_name} === SKIPPED (threshold not set)")
            continue
        print(f"\n=== {ds_name} ===  threshold={thresh}")
        if args.preview:
            preview(ds_name, thresh)
        else:
            run_filter(ds_name, thresh)


if __name__ == "__main__":
    main()
