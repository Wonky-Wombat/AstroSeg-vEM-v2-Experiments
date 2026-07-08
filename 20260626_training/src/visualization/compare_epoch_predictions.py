"""
Side-by-side comparison of two checkpoints' predictions on the same slices:
[image A + pred A overlay] [image B + pred B overlay]

Each side can use its own background image (e.g. raw image for a model trained/evaluated
on raw input, filtered image for a model trained/evaluated on filtered input) so the panel
always shows what that model actually saw. Reads already-computed *_pred_2d.tif files from
two eval archive folders (no re-inference).

Usage (different input images per side, e.g. epoch11-on-raw vs epoch13-on-filtered):
  python compare_epoch_predictions.py \
    --image_dir_a /media/joeylr/Joeylr/datasets/dataset_1_mutant/images \
    --pred_dir_a /media/joeylr/Joeylr/AstroSeg-vEm-v2-Archive/20260628_023934/eval_dataset_1_mutant_epoch11_20260629 \
    --image_dir_b /media/joeylr/Joeylr/datasets/dataset_1_mutant/images_filtered_th_148 \
    --pred_dir_b /media/joeylr/Joeylr/AstroSeg-vEm-v2-Archive/20260629_034326/eval_dataset_1_mutant_epoch13_filteredinput_20260702 \
    --label_a epoch11 --label_b epoch13 \
    --out_dir vis_out/epoch_compare/dataset_1_mutant \
    --n_slices 5
"""

import argparse
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

LABEL_COLORS = {
    1: (0.2, 0.6, 1.0, 0.7),   # astrocyte: blue
    2: (1.0, 0.45, 0.1, 0.7),  # dendrites: orange
}


def remap_multilabel_mask(mask):
    """Raw multilabel -> 3-class mask: 0=bg, 1=astrocyte, 2=dendrites."""
    out = np.zeros_like(mask, dtype=np.uint8)
    out[mask == 1] = 1
    out[mask > 1] = 2
    return out


def find_gt_mask_path(gt_mask_dir, image_filename):
    for cand in [Path(gt_mask_dir) / f"mask{image_filename[5:]}",
                 Path(gt_mask_dir) / image_filename.replace("image", "mask")]:
        if cand.exists():
            return cand
    return None


def mask_to_rgba(mask):
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for label, color in LABEL_COLORS.items():
        rgba[mask == label] = color
    return rgba


def pick_slices(image_dir, n):
    files = sorted(Path(image_dir).glob("*.tif*"))
    if not files:
        raise FileNotFoundError(f"No tif files in {image_dir}")
    indices = np.linspace(0, len(files) - 1, n, dtype=int)
    return [files[i] for i in indices]


def _norm(img_d):
    return (img_d - img_d.min()) / (img_d.max() - img_d.min() + 1e-8)


def save_comparison(img_a, mask_a, img_b, mask_b, out_path, title, label_a, label_b,
                     downsample=4, gt_img=None, gt_mask=None):
    img_a_d = _norm(img_a[::downsample, ::downsample].astype(np.float32))
    img_b_d = _norm(img_b[::downsample, ::downsample].astype(np.float32))
    a_d = mask_a[::downsample, ::downsample]
    b_d = mask_b[::downsample, ::downsample]

    n_panels = 3 if gt_mask is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 6.5))
    fig.suptitle(title, fontsize=11, y=0.99)

    axes[0].imshow(img_a_d, cmap="gray")
    axes[0].imshow(mask_to_rgba(a_d))
    axes[0].set_title(label_a)
    axes[0].axis("off")

    axes[1].imshow(img_b_d, cmap="gray")
    axes[1].imshow(mask_to_rgba(b_d))
    axes[1].set_title(label_b)
    axes[1].axis("off")

    if gt_mask is not None:
        gt_img_d = _norm(gt_img[::downsample, ::downsample].astype(np.float32))
        gt_d = gt_mask[::downsample, ::downsample]
        axes[2].imshow(gt_img_d, cmap="gray")
        axes[2].imshow(mask_to_rgba(gt_d))
        axes[2].set_title("ground truth")
        axes[2].axis("off")

    patches = [
        mpatches.Patch(color=LABEL_COLORS[1][:3], label="astrocyte"),
        mpatches.Patch(color=LABEL_COLORS[2][:3], label="dendrites"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir_a", required=True, help="Background image dir for side A")
    parser.add_argument("--image_dir_b", required=True, help="Background image dir for side B")
    parser.add_argument("--pred_dir_a", required=True)
    parser.add_argument("--pred_dir_b", required=True)
    parser.add_argument("--label_a", default="A")
    parser.add_argument("--label_b", default="B")
    parser.add_argument("--gt_mask_dir", default=None,
                         help="Optional ground-truth multilabel mask dir; adds a 3rd panel using image_dir_a as background")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_slices", type=int, default=5)
    parser.add_argument("--downsample", type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slices = pick_slices(args.image_dir_a, args.n_slices)
    for img_a_path in slices:
        stem = img_a_path.stem
        img_b_path = Path(args.image_dir_b) / img_a_path.name
        pred_a_path = Path(args.pred_dir_a) / f"{stem}_pred_2d.tif"
        pred_b_path = Path(args.pred_dir_b) / f"{stem}_pred_2d.tif"
        if not img_b_path.exists() or not pred_a_path.exists() or not pred_b_path.exists():
            print(f"  Skipping {stem}: missing file "
                  f"(img_b={img_b_path.exists()}, pred_a={pred_a_path.exists()}, pred_b={pred_b_path.exists()})")
            continue

        img_a = tifffile.imread(str(img_a_path))
        img_b = tifffile.imread(str(img_b_path))
        mask_a = tifffile.imread(str(pred_a_path))
        mask_b = tifffile.imread(str(pred_b_path))

        gt_mask = None
        if args.gt_mask_dir:
            gt_path = find_gt_mask_path(args.gt_mask_dir, img_a_path.name)
            if gt_path is None:
                print(f"  Warning: no GT mask found for {stem} in {args.gt_mask_dir}")
            else:
                gt_mask = remap_multilabel_mask(tifffile.imread(str(gt_path)))

        save_comparison(
            img_a, mask_a, img_b, mask_b,
            out_dir / f"{stem}_compare.png",
            title=f"{stem}  |  {args.label_a} vs {args.label_b}",
            label_a=args.label_a, label_b=args.label_b,
            downsample=args.downsample,
            gt_img=img_a, gt_mask=gt_mask,
        )

    print(f"\nAll done. Results in: {out_dir}")


if __name__ == "__main__":
    main()
