"""
Generate 2D TIFF patches from intensity-filtered EM images.

Difference from patch_generation.py:
  The original script uses an intensity threshold (pixels < 10) to detect and
  reject black-border patches. Intensity-filtered images have many valid tissue
  pixels set to 0 by the Otsu filter, so that heuristic produces false rejects.

  This script replaces the intensity-based border filter with a mask-based one:
    - Patches with any foreground label in the mask are always kept.
    - Patches with no foreground are accepted only if the image is NOT all-zero
      (i.e. some tissue signal survives the filter), and even then only 5% of
      the time to maintain a small supply of hard negatives.
    - Patches where both the mask is all-background AND the image is all-zero
      are true scan-border patches and are always discarded.

Label remapping (same as patch_generation.py):
  0 → 0  background
  1 → 1  astrocyte
  >1 → 2  dendrites

Usage:
  python patch_generation_filtered.py \\
    --image_dir /home/joeylr/datasets/dataset_1_mutant/images_filtered_th_148 \\
    --mask_dir  /home/joeylr/datasets/dataset_1_mutant/masks_multilabel \\
    --out_dir   /media/.../vEM_v2_patches_224_filtered/dataset_1_mutant_patches_224 \\
    --patch_size 224 --patches_per_image 400
"""

import os
import argparse
import json
import numpy as np
import tifffile as tiff
from tqdm import tqdm
from glob import glob
import gc
from concurrent.futures import ProcessPoolExecutor
from functools import partial


def extract_patch(arr, y, x, size):
    return np.asarray(arr[y:y + size, x:x + size], dtype=np.uint8)


def process_one_slice(
    i,
    img_paths,
    mask_paths,
    out_dir,
    patch_size,
    patches_per_image,
    fg_sample_prob=0.3,
):
    base_name = os.path.splitext(os.path.basename(img_paths[i]))[0]
    slice_out_dir = os.path.join(out_dir, base_name)
    os.makedirs(slice_out_dir, exist_ok=True)

    with tiff.TiffFile(img_paths[i]) as tif:
        img_curr = tif.asarray(out="memmap")

    mask = None
    has_fg = False
    ys, xs = [], []

    if mask_paths is not None:
        with tiff.TiffFile(mask_paths[i]) as tif:
            raw_mask = tif.asarray(out="memmap")
        # Remap: 0=background, 1=astrocyte, >1=dendrites(2)
        mask = np.zeros_like(raw_mask, dtype=np.uint8)
        mask[raw_mask == 1] = 1
        mask[raw_mask > 1] = 2
        H, W = img_curr.shape
        ys, xs = np.nonzero(mask)
        has_fg = len(ys) > 0
    else:
        H, W = img_curr.shape

    k = 0
    attempts = 0
    max_attempts = patches_per_image * 10
    fg_fractions = []
    all_bg_count = 0

    while k < patches_per_image and attempts < max_attempts:
        attempts += 1
        fg_sampled = False

        if has_fg and np.random.rand() < fg_sample_prob:
            fg_idx = np.random.randint(len(ys))
            cy, cx = ys[fg_idx], xs[fg_idx]
            fg_sampled = True
        else:
            cy, cx = np.random.randint(H), np.random.randint(W)

        y = int(np.clip(cy - patch_size // 2, 0, H - patch_size))
        x = int(np.clip(cx - patch_size // 2, 0, W - patch_size))

        p_curr = extract_patch(img_curr, y, x, patch_size)
        p_mask = extract_patch(mask, y, x, patch_size) if mask is not None else None

        patch_has_fg = p_mask is not None and np.any(p_mask > 0)
        patch_all_zero = np.count_nonzero(p_curr) == 0

        if not patch_has_fg:
            if patch_all_zero:
                # True scan border — always discard
                continue
            else:
                # Filtered tissue with no annotation — keep 5% as hard negatives
                if np.random.rand() > 0.05:
                    continue

        patch_dir = os.path.join(slice_out_dir, f"patch_{k:02d}")
        os.makedirs(patch_dir, exist_ok=True)

        tiff.imwrite(
            os.path.join(patch_dir, "image.tif"), p_curr,
            dtype=np.uint8, compression="zlib", tile=(256, 256), contiguous=True,
        )
        if p_mask is not None:
            tiff.imwrite(
                os.path.join(patch_dir, "mask.tif"), p_mask,
                dtype=np.uint8, compression="zlib", tile=(256, 256), contiguous=True,
            )

        fg_fraction = float(np.mean(p_mask > 0)) if p_mask is not None else None
        patch_meta = {
            "slice_index": i,
            "slice_name": base_name,
            "source_path": img_paths[i],
            "mask_path": mask_paths[i] if mask_paths is not None else None,
            "patch_size": patch_size,
            "bbox": {"x": x, "y": y, "width": patch_size, "height": patch_size},
            "center": {"x": int(cx), "y": int(cy)},
            "fg_sample_prob": fg_sample_prob if has_fg else 0.0,
            "sampled_from_fg": fg_sampled,
            "has_foreground": bool(patch_has_fg),
            "fg_fraction": fg_fraction,
        }
        with open(os.path.join(patch_dir, "patch_info.json"), "w") as f:
            json.dump(patch_meta, f, indent=2)

        k += 1
        if fg_fraction is not None:
            fg_fractions.append(fg_fraction)
            if fg_fraction == 0.0:
                all_bg_count += 1

    del img_curr, mask
    gc.collect()

    if fg_fractions:
        fg_arr = np.array(fg_fractions, dtype=np.float32)
        return {
            "count": int(fg_arr.size),
            "sum": float(fg_arr.sum()),
            "sum_sq": float((fg_arr ** 2).sum()),
            "min": float(fg_arr.min()),
            "max": float(fg_arr.max()),
            "all_bg": int(all_bg_count),
        }
    return {"count": 0, "sum": 0.0, "sum_sq": 0.0, "min": None, "max": None, "all_bg": 0}


def generate_patches(image_dir, mask_dir, out_dir,
                     patch_size=224, patches_per_image=400, fg_sample_prob=0.3):
    print("\n" + "=" * 50)
    print("  Filtered Image Patch Generation Settings  ")
    print("=" * 50)
    print(f"{'Image Directory':<20}: {image_dir}")
    print(f"{'Mask Directory':<20}: {mask_dir or 'None'}")
    print(f"{'Output Directory':<20}: {out_dir}")
    print(f"{'Patch Size':<20}: {patch_size} x {patch_size}")
    print(f"{'Patches / Image':<20}: {patches_per_image}")
    print(f"{'FG Sample Prob':<20}: {fg_sample_prob}")
    print(f"{'Border filter':<20}: mask-based (no intensity threshold)")
    print("=" * 50 + "\n")

    os.makedirs(out_dir, exist_ok=True)

    img_paths = sorted(glob(os.path.join(image_dir, "*.tif*")))
    mask_paths = None
    if mask_dir and mask_dir.lower() != "none":
        mask_paths = sorted(glob(os.path.join(mask_dir, "*.tif*")))
        assert len(img_paths) == len(mask_paths), \
            f"Image/mask count mismatch: {len(img_paths)} vs {len(mask_paths)}"
        print("Mode: Training (masks provided)")
    else:
        print("Mode: Reconstruction (no masks)")

    num_slices = len(img_paths)
    print(f"Found {num_slices} slices — targeting {patches_per_image} patches each.\n")

    process_func = partial(
        process_one_slice,
        img_paths=img_paths,
        mask_paths=mask_paths,
        out_dir=out_dir,
        patch_size=patch_size,
        patches_per_image=patches_per_image,
        fg_sample_prob=fg_sample_prob,
    )

    stats = {"count": 0, "sum": 0.0, "sum_sq": 0.0, "min": None, "max": None, "all_bg": 0}

    with ProcessPoolExecutor(max_workers=2) as executor:
        for result in tqdm(
            executor.map(process_func, range(num_slices)),
            total=num_slices,
            desc="Processing slices",
        ):
            if not result:
                continue
            stats["count"] += result["count"]
            stats["sum"] += result["sum"]
            stats["sum_sq"] += result["sum_sq"]
            stats["all_bg"] += result["all_bg"]
            if result["min"] is not None:
                stats["min"] = result["min"] if stats["min"] is None else min(stats["min"], result["min"])
            if result["max"] is not None:
                stats["max"] = result["max"] if stats["max"] is None else max(stats["max"], result["max"])

    meta = {
        "image_dir": image_dir, "mask_dir": mask_dir, "out_dir": out_dir,
        "patch_size": patch_size, "patches_per_image": patches_per_image,
        "fg_sample_prob": fg_sample_prob,
        "border_filter": "mask-based",
        "num_slices": num_slices,
    }
    meta_path = os.path.join(out_dir, "patch_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)

    if stats["count"] > 0:
        mean = stats["sum"] / stats["count"]
        var = max(0.0, stats["sum_sq"] / stats["count"] - mean ** 2)
        std = float(np.sqrt(var))
        all_bg_ratio = stats["all_bg"] / stats["count"]
        print(f"\nFG Fraction Summary (fraction of foreground pixels per patch)")
        print(f"  mean={mean:.4f}, std={std:.4f}, "
              f"min={stats['min']:.4f}, max={stats['max']:.4f}, "
              f"n={stats['count']}, all_bg_ratio={all_bg_ratio:.4f}")
    else:
        print("\nFG Fraction Summary: n=0")

    print(f"\nDone. Patches saved to: {out_dir}")
    print(f"Metadata:              {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate patches from intensity-filtered EM images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--image_dir", required=True, help="Filtered images directory")
    parser.add_argument("--mask_dir", default=None, help="Masks directory (multilabel)")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--patches_per_image", type=int, default=400)
    parser.add_argument("--fg_sample_prob", type=float, default=0.3)
    args = parser.parse_args()

    generate_patches(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        out_dir=args.out_dir,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        fg_sample_prob=args.fg_sample_prob,
    )
