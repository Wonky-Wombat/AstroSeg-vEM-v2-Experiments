#!/usr/bin/env python
"""Downsample <dataset>/masks_multilabel/ (full-res, one instance-labeled
tif per slice) into a single ds10 stack, matching the xy scale of the
project's existing images_stack_ds10.tif / masks_stack_ds10.tif so it can be
compared slice-for-slice.

Must use nearest-neighbor resize (cv2.INTER_NEAREST) -- masks_multilabel
holds small integer instance IDs (0=bg, 1=astrocyte, 2+=distinct dendrites);
any other interpolation would blend adjacent IDs into new, meaningless values
at object boundaries.

Only dataset_1_mutant and dataset_2_ctrl have masks_multilabel/ (real,
manually-traced multi-object ground truth) -- dataset_3_ctrl/dataset_4_mutant
only have the binary masks/, so watershed can't be checked against ground
truth there, only run diagnostically.

Usage:
    conda run -n astro python downsample_multilabel.py \\
        --dataset_dir /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets/dataset_1_mutant \\
        --downsample_xy 10 \\
        --out /media/joeylr/Joeylr/z_interpolation_experiments/.../dataset_1_mutant_masks_multilabel_ds10.tif
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile
from tqdm import tqdm

cv2.setNumThreads(2)


def downsample_multilabel_stack(dataset_dir: Path, downsample_xy: int, pattern: str = "*.tif"):
    files = sorted((dataset_dir / "masks_multilabel").glob(pattern))
    if not files:
        raise ValueError(f"No files matching {pattern!r} in {dataset_dir / 'masks_multilabel'}")

    first = tifffile.imread(files[0])
    h, w = first.shape
    target_h, target_w = max(1, h // downsample_xy), max(1, w // downsample_xy)

    stack = np.empty((len(files), target_h, target_w), dtype=first.dtype)
    for i, f in enumerate(tqdm(files, desc=f"{dataset_dir.name} downsample multilabel")):
        img = first if i == 0 else tifffile.imread(f)
        stack[i] = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return stack


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--downsample_xy", type=int, default=10)
    parser.add_argument("--pattern", type=str, default="*.tif")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    stack = downsample_multilabel_stack(args.dataset_dir, args.downsample_xy, args.pattern)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(args.out, stack)
    print(f"Wrote {stack.shape} {stack.dtype} -> {args.out}")


if __name__ == "__main__":
    main()
