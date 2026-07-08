"""
Crop dataset_4_mutant images and masks to remove the right black border
and fix the image/mask width mismatch (image: 22080, mask: 23080).

Crop params from dataset_4_mutant/masks/bbox_results.txt + crop.py:
  bbox:   xmin=788,  ymin=4088, xmax=14396, ymax=14362
  center: (7592, 9225),  crop window: 14000×11000
  result: x=[592:14592], y=[3725:14725]

Both image and mask are cropped with identical coordinates, so alignment
is guaranteed. The mask's extra 1000px on the right are all background (0).

Output: {dataset_dir}/../dataset_4_mutant_aligned/images/ and .../masks/

Usage:
    python crop_datasets.py
    python crop_datasets.py --masks-dir masks_multilabel
"""

import argparse
import time
from pathlib import Path

import tifffile

DATASET_DIR = Path("/media/joeylr/Elements/Astrocyte_project_archive"
                   "/datasets_dendrites_astrocytes/dataset_4_mutant")
OUTPUT_DIR  = DATASET_DIR.parent / "dataset_4_mutant_aligned"

XMIN, XMAX = 592,  14592
YMIN, YMAX = 3725, 14725


def crop_dir(src_dir: Path, out_dir: Path, prefix: str):
    tifs = sorted(f for f in src_dir.iterdir() if f.suffix in (".tif", ".tiff"))
    if not tifs:
        print(f"  No tif files in {src_dir}, skipping.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  {src_dir.name}/ → cropped/  ({len(tifs)} files)")

    for i, fpath in enumerate(tifs):
        arr = tifffile.imread(str(fpath))
        x2 = min(XMAX, arr.shape[1])  # handles mask width > image width
        cropped = arr[YMIN:YMAX, XMIN:x2]
        tifffile.imwrite(str(out_dir / f"{prefix}_{i+1:03d}.tif"), cropped)

    print(f"    output shape: {cropped.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks-dir", default="masks",
                        help="Mask subfolder name (default: masks)")
    args = parser.parse_args()

    print(f"dataset_4_mutant  crop: x=[{XMIN}:{XMAX}], y=[{YMIN}:{YMAX}]"
          f"  → {YMAX-YMIN}×{XMAX-XMIN} px")

    t0 = time.time()
    crop_dir(DATASET_DIR / "images",       OUTPUT_DIR / "images", "image")
    crop_dir(DATASET_DIR / args.masks_dir, OUTPUT_DIR / "masks",  "mask")
    print(f"\ntotal: {time.time()-t0:.1f}s  |  output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
