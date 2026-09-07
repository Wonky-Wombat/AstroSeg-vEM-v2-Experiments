#!/usr/bin/env python
"""Validate distance-transform + marker watershed against REAL multi-instance
ground truth (masks_multilabel/, human-traced in PyReconstruct: label 1 =
the target astrocyte, label 2+ = each individually-named dendrite object
touching/near it -- see 20260716_pipeline/preprocessing/jser2mask.py).

Only dataset_1_mutant and dataset_2_ctrl have masks_multilabel/. This is a
much stronger test than a synthetic self-test: for every slice, take the
*binary* union of all real objects (what the current pipeline's plain
masks/ folder already looks like -- no per-object distinction) and ask
watershed to reconstruct which pixels belong to which of the real, separate
objects, then score the reconstruction against the real per-object labels.

Metric: Adjusted Rand Index (sklearn.metrics.adjusted_rand_score) between
predicted and ground-truth per-pixel instance labels, restricted to
foreground pixels (background trivially agrees on both sides and would
inflate the score). 1.0 = perfect instance partition (up to relabeling),
0.0 = no better than random.

Usage:
    conda run -n astro python validate_watershed.py \\
        --dataset_dir /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets/dataset_1_mutant \\
        --multilabel_ds10 /media/joeylr/Joeylr/watershed_instance_seg/dataset_1_mutant_masks_multilabel_ds10.tif \\
        --out_dir /media/joeylr/Joeylr/watershed_instance_seg/dataset_1_mutant
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from sklearn.metrics import adjusted_rand_score
from skimage.color import label2rgb
from tqdm import tqdm

from watershed_seg import watershed_split

MIN_DISTANCE_SWEEP = (5, 10, 20, 40, 60, 90, 130, 180)


def _ari_vs_gt(gt_labels: np.ndarray, pred_labels: np.ndarray, binary: np.ndarray) -> float:
    if not binary.any():
        return 1.0  # both empty, trivially "correct"
    return float(adjusted_rand_score(gt_labels[binary], pred_labels[binary]))


def score_slice(gt_labels: np.ndarray, min_distance: int):
    """Score watershed AND a plain-connected-components baseline (scipy.ndimage.label,
    no splitting at all -- just "how many disconnected 2D blobs are there") against
    the same ground truth. The baseline matters here because masks_multilabel labels
    objects by their real 3D identity: a single branching astrocyte can appear as
    several spatially disconnected pieces within one 2D slice, and ANY purely-2D
    method -- watershed included -- will always give those disconnected pieces
    different instance IDs, the same way plain connected-components would, for a
    reason that has nothing to do with whether watershed can split touching blobs.
    Comparing watershed's ARI to the CC-only ARI isolates the thing we actually
    care about: does watershed's *extra* splitting (beyond mere disconnectivity)
    help or hurt, versus just leaving each disconnected 2D piece as its own instance."""
    binary = gt_labels > 0
    pred_labels, distance = watershed_split(binary, min_distance=min_distance)
    cc_labels, _ = ndi.label(binary)

    n_gt = len(set(np.unique(gt_labels).tolist()) - {0})
    n_pred = len(set(np.unique(pred_labels).tolist()) - {0})
    n_cc = len(set(np.unique(cc_labels).tolist()) - {0})

    ari_watershed = _ari_vs_gt(gt_labels, pred_labels, binary)
    ari_cc_baseline = _ari_vs_gt(gt_labels, cc_labels, binary)

    metrics = {
        "n_gt": n_gt, "n_pred": n_pred, "n_cc_baseline": n_cc,
        "ari": ari_watershed, "ari_cc_baseline": ari_cc_baseline,
    }
    return metrics, pred_labels, cc_labels, distance


def sweep_min_distance(multilabel_stack: np.ndarray) -> int:
    """Pick the min_distance (from MIN_DISTANCE_SWEEP) with the best mean ARI
    across every slice that actually has foreground, evaluated once up front
    so the qualitative panels below use a real, chosen hyperparameter instead
    of an arbitrary default."""
    best_md, best_mean_ari = None, -1.0
    for md in MIN_DISTANCE_SWEEP:
        aris = []
        for z in range(multilabel_stack.shape[0]):
            gt = multilabel_stack[z]
            if not (gt > 0).any():
                continue
            metrics, _, _, _ = score_slice(gt, md)
            aris.append(metrics["ari"])
        mean_ari = float(np.mean(aris)) if aris else 0.0
        print(f"  min_distance={md}: mean ARI over {len(aris)} slices = {mean_ari:.4f}")
        if mean_ari > best_mean_ari:
            best_md, best_mean_ari = md, mean_ari
    return best_md


def save_qualitative_panel(out_path: Path, raw_img, gt_labels, pred_labels, cc_labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt_rgb = label2rgb(gt_labels, bg_label=0)
    pred_rgb = label2rgb(pred_labels, bg_label=0)
    cc_rgb = label2rgb(cc_labels, bg_label=0)

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    axes[0].imshow(raw_img, cmap="gray")
    axes[0].set_title("raw image")
    axes[1].imshow(gt_rgb)
    axes[1].set_title("ground truth instances\n(masks_multilabel, 3D-object identity)")
    axes[2].imshow(cc_rgb)
    axes[2].set_title("baseline: plain connected\ncomponents (no watershed)")
    axes[3].imshow(pred_rgb)
    axes[3].set_title("watershed predicted instances")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_dir", type=Path, required=True, help="For images_stack_ds10.tif (visualization only)")
    parser.add_argument("--multilabel_ds10", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_qualitative", type=int, default=6, help="How many multi-instance slices to save panels for")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    multilabel = tifffile.imread(args.multilabel_ds10)
    images = tifffile.imread(args.dataset_dir / "images_stack_ds10.tif")
    name = args.dataset_dir.name

    print(f"[{name}] sweeping min_distance over {MIN_DISTANCE_SWEEP} ...")
    best_min_distance = sweep_min_distance(multilabel)
    print(f"[{name}] chosen min_distance = {best_min_distance}")

    rows = []
    for z in tqdm(range(multilabel.shape[0]), desc=f"{name} scoring all slices"):
        gt = multilabel[z]
        metrics, pred_labels, cc_labels, _ = score_slice(gt, best_min_distance)
        rows.append({"z_index": z, **metrics})

    csv_path = args.out_dir / f"{name}_watershed_vs_gt.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fg_rows = [r for r in rows if r["n_gt"] > 0]
    multi_rows = [r for r in rows if r["n_gt"] > 1]
    summary = {
        "dataset": name,
        "chosen_min_distance": best_min_distance,
        "n_slices": len(rows),
        "n_slices_with_multiple_gt_instances": len(multi_rows),
        "mean_ari_all_fg_slices": float(np.mean([r["ari"] for r in fg_rows])) if fg_rows else None,
        "mean_ari_cc_baseline_all_fg_slices": float(np.mean([r["ari_cc_baseline"] for r in fg_rows])) if fg_rows else None,
        "mean_ari_multi_instance_slices": float(np.mean([r["ari"] for r in multi_rows])) if multi_rows else None,
        "mean_ari_cc_baseline_multi_instance_slices": float(np.mean([r["ari_cc_baseline"] for r in multi_rows])) if multi_rows else None,
        "mean_n_gt": float(np.mean([r["n_gt"] for r in fg_rows])) if fg_rows else None,
        "mean_n_pred": float(np.mean([r["n_pred"] for r in fg_rows])) if fg_rows else None,
        "mean_n_cc_baseline": float(np.mean([r["n_cc_baseline"] for r in fg_rows])) if fg_rows else None,
    }
    (args.out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Qualitative panels: pick by how much watershed's ARI differs from the
    # CC-only baseline (not just "worst raw ARI", which -- per the summary
    # above -- is mostly explained by the CC-vs-3D-object mismatch, not by
    # watershed itself). Half the panels are where watershed helps the most
    # relative to the baseline, half are where it hurts the most.
    for r in multi_rows:
        r["ari_minus_baseline"] = r["ari"] - r["ari_cc_baseline"]
    half = max(1, args.n_qualitative // 2)
    helps_most = sorted(multi_rows, key=lambda r: -r["ari_minus_baseline"])[:half]
    hurts_most = sorted(multi_rows, key=lambda r: r["ari_minus_baseline"])[:half]

    for tag, picks in (("helps", helps_most), ("hurts", hurts_most)):
        for r in picks:
            z = r["z_index"]
            gt = multilabel[z]
            _, pred_labels, cc_labels, _ = score_slice(gt, best_min_distance)
            save_qualitative_panel(
                args.out_dir / f"{tag}_z{z:03d}_ws{r['ari']:.2f}_cc{r['ari_cc_baseline']:.2f}.png",
                images[z], gt, pred_labels, cc_labels,
            )

    print(f"Wrote CSV + summary + {len(helps_most) + len(hurts_most)} qualitative panels to {args.out_dir}")


if __name__ == "__main__":
    main()
