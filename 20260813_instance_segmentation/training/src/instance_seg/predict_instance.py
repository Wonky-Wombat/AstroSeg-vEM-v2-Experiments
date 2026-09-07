"""
Phase-1 instance-segmentation prototype inference: sliding-window inference
with the 11-channel (semantic + affinity + LSD) model from train_instance.py,
watershed post-processing (instance_postprocess.py), and evaluation against
dataset_2_ctrl's raw instance-ID masks (masks_multilabel/) using
scikit-image's Adapted Rand Error / Variation of Information.

build_model/build_patch_coords are reused unchanged from the existing
semantic pipeline (20260716_pipeline/training/src/segmentation/evaluation.py)
via _baseline.py.

Usage:
  python predict_instance.py \
    --checkpoint checkpoints/.../instance_unet_mit_b2_epoch05_dice0.xxxx_2d.pth \
    --image_dir  /media/joeylr/Joeylr/datasets/dataset_2_ctrl/images_filtered_th_166 \
    --mask_dir   /media/joeylr/Joeylr/datasets/dataset_2_ctrl/masks_multilabel \
    --slice_names image_071.tif image_080.tif \
    --out_dir vis_out/predict_instance
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from torchvision import transforms
from skimage.metrics import adapted_rand_error, variation_of_information
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from instance_seg._baseline import baseline_evaluation
from instance_seg.instance_postprocess import watershed_from_affinities

build_model = baseline_evaluation.build_model
build_patch_coords = baseline_evaluation.build_patch_coords

NUM_SEMANTIC_CLASSES = 3
N_AFFINITY_CHANNELS = 2
N_LSD_CHANNELS = 6
TOTAL_CHANNELS = NUM_SEMANTIC_CLASSES + N_AFFINITY_CHANNELS + N_LSD_CHANNELS


def infer_instance_sliding_window(model, img, patch_size=224, overlap=0.5,
                                  batch_size=32, device="cuda",
                                  mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    """Sliding-window inference that keeps semantic/affinity/lsd channel
    groups separate (unlike evaluation.inference_sliding_window, which
    softmaxes across all output channels together)."""
    H, W = img.shape
    coords = build_patch_coords(H, W, patch_size, overlap)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])

    sem_prob_map = np.zeros((NUM_SEMANTIC_CLASSES, H, W), dtype=np.float32)
    aff_prob_map = np.zeros((N_AFFINITY_CHANNELS, H, W), dtype=np.float32)
    lsd_sum_map = np.zeros((N_LSD_CHANNELS, H, W), dtype=np.float32)
    weight_map = np.zeros((H, W), dtype=np.float32)

    batch_tensors, batch_coords = [], []

    def flush():
        if not batch_tensors:
            return
        batch = torch.stack(batch_tensors, dim=0).to(device)
        with torch.no_grad():
            logits = model(batch)
        sem = torch.softmax(logits[:, :NUM_SEMANTIC_CLASSES], dim=1).cpu().numpy()
        aff = torch.sigmoid(logits[:, NUM_SEMANTIC_CLASSES:NUM_SEMANTIC_CLASSES + N_AFFINITY_CHANNELS]).cpu().numpy()
        lsd = logits[:, NUM_SEMANTIC_CLASSES + N_AFFINITY_CHANNELS:].cpu().numpy()
        for s, a, l, (y0, y1, x0, x1) in zip(sem, aff, lsd, batch_coords):
            sem_prob_map[:, y0:y1, x0:x1] += s
            aff_prob_map[:, y0:y1, x0:x1] += a
            lsd_sum_map[:, y0:y1, x0:x1] += l
            weight_map[y0:y1, x0:x1] += 1.0
        batch_tensors.clear()
        batch_coords.clear()

    with torch.no_grad():
        for y0, y1, x0, x1 in coords:
            p = img[y0:y1, x0:x1].astype(np.float32)
            if p.max() > 1:
                p /= 255.0
            patch_stack = np.stack([p, p, p], axis=-1)
            batch_tensors.append(transform(patch_stack))
            batch_coords.append((y0, y1, x0, x1))
            if len(batch_tensors) >= batch_size:
                flush()
        flush()

    weight_map = np.maximum(weight_map, 1e-8)
    sem_prob_map /= weight_map[None]
    aff_prob_map /= weight_map[None]
    lsd_sum_map /= weight_map[None]

    sem_pred = np.argmax(sem_prob_map, axis=0).astype(np.uint8)
    return sem_pred, aff_prob_map, lsd_sum_map


def instance_labels_to_rgba(labels, alpha=0.7, seed=0):
    """Deterministic pseudo-random colour per instance id, id 0 transparent."""
    rng = np.random.default_rng(seed)
    max_id = int(labels.max())
    palette = rng.uniform(0.15, 0.95, size=(max_id + 1, 3))
    rgba = np.zeros((*labels.shape, 4), dtype=np.float32)
    fg = labels > 0
    rgba[fg, :3] = palette[labels[fg]]
    rgba[fg, 3] = alpha
    return rgba


def save_instance_overlay(img, gt_labels, pred_labels, out_path, title, downsample=4):
    img_d = img[::downsample, ::downsample].astype(np.float32)
    gt_d = gt_labels[::downsample, ::downsample]
    pred_d = pred_labels[::downsample, ::downsample]
    img_norm = (img_d - img_d.min()) / (img_d.max() - img_d.min() + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle(title, fontsize=11)

    axes[0].imshow(img_norm, cmap="gray")
    axes[0].imshow(instance_labels_to_rgba(gt_d, seed=0))
    axes[0].set_title(f"Ground truth ({len(np.unique(gt_d)) - 1} instances)")
    axes[0].axis("off")

    axes[1].imshow(img_norm, cmap="gray")
    axes[1].imshow(instance_labels_to_rgba(pred_d, seed=1))
    axes[1].set_title(f"Prediction ({len(np.unique(pred_d)) - 1} instances)")
    axes[1].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--mask_dir", required=True, help="masks_multilabel dir (raw instance IDs)")
    parser.add_argument("--slice_names", nargs="+", required=True,
                        help="e.g. image_071.tif image_080.tif")
    parser.add_argument("--out_dir", default="vis_out/predict_instance")
    parser.add_argument("--arch_type", default="unet")
    parser.add_argument("--encoder_name", default="mit_b2")
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed_threshold", type=float, default=0.9)
    parser.add_argument("--downsample", type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    model = build_model(
        weights_path=args.checkpoint, arch_type=args.arch_type, encoder_name=args.encoder_name,
        device=device, input_size=args.patch_size, num_classes=TOTAL_CHANNELS,
    )

    image_dir, mask_dir = Path(args.image_dir), Path(args.mask_dir)
    all_metrics = []

    for name in args.slice_names:
        img_path = image_dir / name
        mask_path = mask_dir / name.replace("image", "mask")
        print(f"\n=== {name} ===")

        img = tifffile.imread(str(img_path))
        gt_labels = tifffile.imread(str(mask_path)).astype(np.int32)

        sem_pred, aff_probs, _lsd = infer_instance_sliding_window(
            model, img, patch_size=args.patch_size, overlap=args.overlap,
            batch_size=args.batch_size, device=device,
        )
        fg_mask = sem_pred > 0
        pred_labels = watershed_from_affinities(aff_probs, fg_mask, seed_threshold=args.seed_threshold)

        tifffile.imwrite(out_dir / f"{Path(name).stem}_instance_pred.tif", pred_labels)

        are, prec, rec = adapted_rand_error(gt_labels, pred_labels)
        voi_split, voi_merge = variation_of_information(gt_labels, pred_labels)
        n_gt = len(np.unique(gt_labels)) - (1 if 0 in gt_labels else 0)
        n_pred = len(np.unique(pred_labels)) - (1 if 0 in pred_labels else 0)

        print(f"  GT instances: {n_gt}  |  Predicted instances: {n_pred}")
        print(f"  Adapted Rand Error: {are:.4f} (precision={prec:.4f}, recall={rec:.4f})")
        print(f"  VOI: split={voi_split:.4f}  merge={voi_merge:.4f}  total={voi_split + voi_merge:.4f}")

        all_metrics.append({
            "slice": name, "n_gt": n_gt, "n_pred": n_pred,
            "adapted_rand_error": are, "precision": prec, "recall": rec,
            "voi_split": voi_split, "voi_merge": voi_merge,
        })

        save_instance_overlay(
            img, gt_labels, pred_labels, out_dir / f"{Path(name).stem}_overlay.png",
            title=name, downsample=args.downsample,
        )

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for m in all_metrics:
        print(f"{m['slice']}: ARE={m['adapted_rand_error']:.4f}  "
              f"VOI={m['voi_split'] + m['voi_merge']:.4f}  "
              f"GT/pred instances={m['n_gt']}/{m['n_pred']}")


if __name__ == "__main__":
    main()
