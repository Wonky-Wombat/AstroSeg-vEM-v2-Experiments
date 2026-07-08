"""
Run sliding-window inference on N evenly-spaced slices from each dataset
and save prediction masks + coloured overlays for visual inspection.

Label colours:
  0 background  → transparent
  1 astrocyte   → blue  (0.2, 0.6, 1.0)
  2 dendrites   → orange (1.0, 0.45, 0.1)

Usage:
  python predict_samples.py \
    --checkpoint checkpoints/.../segformer_unet_mit_b2_epoch05_dice0.7099_2d.pth \
    --out_dir vis_out/predict_samples \
    --n_slices 5
"""

import argparse
import sys
import os
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from segmentation.evaluation import build_model, inference_sliding_window

DATASETS = {
    "dataset_1_mutant": {
        "image_dir": "/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes/dataset_1_mutant/images",
        "mask_dir":  "/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes/dataset_1_mutant/masks_multilabel"
                     if Path("/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes/dataset_1_mutant/masks_multilabel").exists()
                     else "/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes/dataset_1_mutant/masks",
    },
    "dataset_2_ctrl": {
        "image_dir": "/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes/dataset_2_ctrl/images",
        "mask_dir":  "/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes/dataset_2_ctrl/masks_multilabel",
    },
}

LABEL_COLORS = {
    0: (0.0,  0.0,  0.0,  0.0),   # background: transparent
    1: (0.2,  0.6,  1.0,  0.7),   # astrocyte: blue
    2: (1.0,  0.45, 0.1,  0.7),   # dendrites: orange
}
LABEL_NAMES = {1: "astrocyte", 2: "dendrites"}


def remap_mask(mask):
    """Raw multilabel → 3-class (0=bg, 1=astrocyte, 2=dendrites)."""
    out = np.zeros_like(mask, dtype=np.uint8)
    out[mask == 1] = 1
    out[mask > 1]  = 2
    return out


def mask_to_rgba(mask):
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for label, color in LABEL_COLORS.items():
        rgba[mask == label] = color
    return rgba


def save_overlay(img, gt_mask, pred_mask, out_path, title, downsample=4):
    img_d      = img[::downsample, ::downsample].astype(np.float32)
    gt_d       = gt_mask[::downsample, ::downsample]
    pred_d     = pred_mask[::downsample, ::downsample]

    img_norm = (img_d - img_d.min()) / (img_d.max() - img_d.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(title, fontsize=11)

    axes[0].imshow(img_norm, cmap="gray")
    axes[0].imshow(mask_to_rgba(gt_d))
    axes[0].set_title("Ground truth")
    axes[0].axis("off")

    axes[1].imshow(img_norm, cmap="gray")
    axes[1].imshow(mask_to_rgba(pred_d))
    axes[1].set_title("Prediction")
    axes[1].axis("off")

    # difference
    diff = np.zeros((*gt_d.shape, 4), dtype=np.float32)
    diff[(gt_d > 0) & (pred_d == 0)]  = (1.0, 0.0, 0.0, 0.6)  # FN: red
    diff[(gt_d == 0) & (pred_d > 0)]  = (1.0, 1.0, 0.0, 0.6)  # FP: yellow
    diff[(gt_d > 0) & (pred_d > 0)]   = (0.0, 1.0, 0.0, 0.4)  # TP: green
    axes[2].imshow(img_norm, cmap="gray")
    axes[2].imshow(diff)
    axes[2].set_title("Diff (green=TP, red=FN, yellow=FP)")
    axes[2].axis("off")

    patches = [
        mpatches.Patch(color=LABEL_COLORS[1][:3], label="astrocyte"),
        mpatches.Patch(color=LABEL_COLORS[2][:3], label="dendrites"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def pick_slices(image_dir, n):
    files = sorted(Path(image_dir).glob("*.tif*"))
    if len(files) == 0:
        raise FileNotFoundError(f"No tif files in {image_dir}")
    indices = np.linspace(0, len(files) - 1, n, dtype=int)
    return [files[i] for i in indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", default="vis_out/predict_samples")
    parser.add_argument("--n_slices", type=int, default=5)
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--downsample", type=int, default=4,
                        help="Downsample factor for overlay images (default: 4)")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    model = build_model(
        weights_path=args.checkpoint,
        arch_type="unet",
        encoder_name="mit_b2",
        device=args.device,
        input_size=args.patch_size,
    )

    for ds_name, paths in DATASETS.items():
        print(f"\n=== {ds_name} ===")
        out_ds = out_root / ds_name
        out_ds.mkdir(exist_ok=True)

        slices = pick_slices(paths["image_dir"], args.n_slices)
        mask_dir = Path(paths["mask_dir"])

        for img_path in tqdm(slices, desc=ds_name, unit="slice"):
            fname = img_path.name
            stem  = img_path.stem
            print(f"  {fname}")

            img = tifffile.imread(str(img_path))

            # find matching GT mask
            gt_mask = None
            for cand in [mask_dir / fname,
                         mask_dir / fname.replace("image", "mask"),
                         mask_dir / (stem.replace("image", "mask") + ".tif")]:
                if cand.exists():
                    raw = tifffile.imread(str(cand))
                    gt_mask = remap_mask(raw)
                    break

            pred_path = out_ds / f"{stem}_pred.tif"
            metrics = inference_sliding_window(
                model, img, str(pred_path),
                patch_size=args.patch_size,
                batch_size=args.batch_size,
                device=args.device,
                gt_mask=gt_mask,
                overlap=args.overlap,
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5],
            )

            pred = tifffile.imread(str(pred_path))

            if metrics:
                print(f"    dice={metrics.get('dice', 0):.4f}  "
                      f"iou={metrics.get('iou', 0):.4f}")

            if gt_mask is not None:
                save_overlay(
                    img, gt_mask, pred,
                    out_ds / f"{stem}_overlay.png",
                    title=f"{ds_name}  |  {fname}",
                    downsample=args.downsample,
                )

    print(f"\nAll done. Results in: {out_root}")


if __name__ == "__main__":
    main()
