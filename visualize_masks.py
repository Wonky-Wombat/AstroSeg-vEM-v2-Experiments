"""
Mask label visualization for dendrite/astrocyte datasets.

Datasets:
  dataset_1_mutant : 110 slices, labels 0-4
  dataset_2_ctrl   : 88  slices, labels 0-1
  dataset_3_ctrl   : 53  slices, labels 0-1
  dataset_4_mutant : 83  slices, labels 0-1

Usage:
  python visualize_masks.py                       # visualize all datasets, first slice
  python visualize_masks.py --dataset dataset_1_mutant --slice 5 --downsample 16
  python visualize_masks.py --all-slices --dataset dataset_1_mutant --output-dir ./vis_out
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import tifffile


BASE_DIR = Path("/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes")

DATASETS = [
    "dataset_1_mutant",
    "dataset_2_ctrl",
    "dataset_3_ctrl",
    "dataset_4_mutant",
]

# Color palette: index 0 = background (transparent), 1+ = distinct colors
LABEL_COLORS = {
    0: (0.0,  0.0,  0.0,  0.0),   # background: fully transparent
    1: (0.2,  0.6,  1.0,  0.7),   # blue   – e.g. astrocyte
    2: (1.0,  0.35, 0.1,  0.7),   # orange – e.g. dendrite
    3: (0.15, 0.8,  0.3,  0.7),   # green
    4: (0.9,  0.2,  0.8,  0.7),   # magenta
    5: (1.0,  0.9,  0.1,  0.7),   # yellow
}

LABEL_NAMES = {
    0: "background",
    1: "label_1",
    2: "label_2",
    3: "label_3",
    4: "label_4",
    5: "label_5",
}


def load_tif(path: Path, downsample: int = 1) -> np.ndarray:
    arr = tifffile.imread(str(path))
    if downsample > 1:
        arr = arr[::downsample, ::downsample]
    return arr


def mask_to_rgba(mask: np.ndarray) -> np.ndarray:
    """Convert label mask to RGBA image using LABEL_COLORS."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for label, color in LABEL_COLORS.items():
        rgba[mask == label] = color
    return rgba


def visualize_single(
    dataset_name: str,
    slice_idx: int = 1,
    downsample: int = 8,
    output_path: Path | None = None,
    show: bool = True,
    alpha_image: float = 0.85,
):
    dataset_dir = BASE_DIR / dataset_name
    mask_path = dataset_dir / "masks" / f"mask_{slice_idx:03d}.tif"
    image_path = dataset_dir / "images" / f"image_{slice_idx:03d}.tif"

    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    print(f"Loading {mask_path.name} (downsample={downsample})…")
    mask = load_tif(mask_path, downsample)
    labels = np.unique(mask)

    has_image = image_path.exists()
    if has_image:
        print(f"Loading {image_path.name}…")
        img = load_tif(image_path, downsample)

    # Build figure
    fig, axes = plt.subplots(1, 3 if has_image else 2, figsize=(18 if has_image else 12, 6))
    fig.suptitle(
        f"{dataset_name}  |  slice {slice_idx:03d}  |  downsample ×{downsample}\n"
        f"labels present: {labels.tolist()}  |  shape: {mask.shape}",
        fontsize=11,
    )

    col = 0

    # ── Raw image (if available) ────────────────────────────────────────────
    if has_image:
        ax = axes[col]; col += 1
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_title("Raw image (EM)")
        ax.axis("off")

    # ── Colored mask only ──────────────────────────────────────────────────
    ax = axes[col]; col += 1
    rgba = mask_to_rgba(mask)
    # White background so transparent areas are visible
    bg = np.ones((*mask.shape, 3), dtype=np.float32)
    ax.imshow(bg, interpolation="nearest")
    ax.imshow(rgba, interpolation="nearest")
    ax.set_title("Mask (colored labels)")
    ax.axis("off")

    # ── Overlay ─────────────────────────────────────────────────────────────
    ax = axes[col]; col += 1
    if has_image:
        # Normalize image to [0,1]
        img_norm = img.astype(np.float32)
        img_norm = (img_norm - img_norm.min()) / (img_norm.max() - img_norm.min() + 1e-8)
        ax.imshow(img_norm, cmap="gray", interpolation="nearest", alpha=alpha_image)
    else:
        ax.set_facecolor("black")
    ax.imshow(rgba, interpolation="nearest")
    ax.set_title("Overlay" if has_image else "Mask (colored labels)")
    ax.axis("off")

    # ── Legend ──────────────────────────────────────────────────────────────
    patches = []
    for lbl in sorted(labels):
        if lbl == 0:
            continue  # skip background in legend
        c = LABEL_COLORS.get(lbl, (0.5, 0.5, 0.5, 0.7))
        patches.append(mpatches.Patch(color=c[:3], label=f"{lbl}: {LABEL_NAMES.get(lbl, str(lbl))}"))
    if patches:
        fig.legend(handles=patches, loc="lower center", ncol=len(patches), fontsize=10,
                   bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def visualize_all_slices(
    dataset_name: str,
    downsample: int = 16,
    output_dir: Path = Path("./vis_out"),
):
    dataset_dir = BASE_DIR / dataset_name
    mask_dir = dataset_dir / "masks"
    masks = sorted(mask_dir.glob("mask_*.tif"))
    out = Path(output_dir) / dataset_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {len(masks)} slices → {out}")
    for mp in masks:
        idx = int(mp.stem.split("_")[-1])
        visualize_single(
            dataset_name,
            slice_idx=idx,
            downsample=downsample,
            output_path=out / f"vis_{mp.stem}.png",
            show=False,
        )
    print("Done.")


def visualize_overview(downsample: int = 16, output_path: Path | None = None, show: bool = True):
    """One figure with the first slice from every dataset side-by-side."""
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6 * len(DATASETS), 6))
    fig.suptitle("Overview – first slice of each dataset", fontsize=13)

    for ax, ds in zip(axes, DATASETS):
        mask_path = BASE_DIR / ds / "masks" / "mask_001.tif"
        if not mask_path.exists():
            ax.set_visible(False)
            continue
        mask = load_tif(mask_path, downsample)
        rgba = mask_to_rgba(mask)
        labels = np.unique(mask)
        bg = np.ones((*mask.shape, 3), dtype=np.float32)
        ax.imshow(bg, interpolation="nearest")
        ax.imshow(rgba, interpolation="nearest")
        ax.set_title(f"{ds}\nlabels: {labels.tolist()}", fontsize=9)
        ax.axis("off")

    # Shared legend
    patches = [mpatches.Patch(color=LABEL_COLORS[l][:3], label=f"{l}: {LABEL_NAMES[l]}")
               for l in sorted(LABEL_COLORS) if l != 0]
    fig.legend(handles=patches, loc="lower center", ncol=len(patches), fontsize=10,
               bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize mask labels")
    parser.add_argument("--dataset", choices=DATASETS, default=None,
                        help="Dataset to visualize (default: overview of all)")
    parser.add_argument("--slice", type=int, default=1, metavar="N",
                        help="Slice index to visualize (default: 1)")
    parser.add_argument("--downsample", type=int, default=8, metavar="F",
                        help="Downsample factor – e.g. 8 means every 8th pixel (default: 8)")
    parser.add_argument("--all-slices", action="store_true",
                        help="Export all slices to --output-dir (requires --dataset)")
    parser.add_argument("--output-dir", type=Path, default=Path("./vis_out"),
                        help="Output directory for --all-slices (default: ./vis_out)")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not open interactive window, only save files")
    args = parser.parse_args()

    show = not args.no_show

    if args.all_slices:
        if args.dataset is None:
            parser.error("--all-slices requires --dataset")
        visualize_all_slices(args.dataset, downsample=args.downsample, output_dir=args.output_dir)
    elif args.dataset is None:
        # Overview: all datasets, first slice
        visualize_overview(downsample=args.downsample, show=show,
                           output_path=args.output_dir / "overview.png" if args.no_show else None)
    else:
        out = args.output_dir / args.dataset / f"vis_mask_{args.slice:03d}.png" if args.no_show else None
        visualize_single(args.dataset, slice_idx=args.slice,
                         downsample=args.downsample, output_path=out, show=show)


if __name__ == "__main__":
    main()
