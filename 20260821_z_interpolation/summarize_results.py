#!/usr/bin/env python
"""Consolidate zstack_gap_analysis.py + leaveoneout_stack_validation.py
output into the summary charts/tables referenced in EXPERIMENT_LOG.md:
  1. adjacent real-slice Dice per dataset (how different are real neighbors)
  2. leave-one-out mask-route Dice, typical vs worst-case index
  3. leave-one-out image-route SSIM, Farneback vs naive-average baseline

Run this after both zstack_gap_analysis.py and leaveoneout_stack_validation.py
have produced their JSON summaries.

Usage:
    conda run -n astro python summarize_results.py \\
        --gap_analysis_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis \\
        --leaveoneout_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_leaveoneout \\
        --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_summary
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def plot_adjacent_dice(gap_summary: dict, out_path: Path):
    datasets = list(gap_summary.keys())
    means = [gap_summary[d]["dice"]["mean"] for d in datasets]
    medians = [gap_summary[d]["dice"]["median"] for d in datasets]
    mins = [gap_summary[d]["dice"]["min"] for d in datasets]

    x = np.arange(len(datasets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, means, width, label="mean")
    ax.bar(x, medians, width, label="median")
    ax.bar(x + width, mins, width, label="min (worst pair)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylabel("Dice(mask_i, mask_i+1)")
    ax.set_title("How similar are adjacent REAL mask slices? (no interpolation involved)")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_leaveoneout_mask_dice(loo: dict, out_path: Path):
    datasets = list(loo.keys())
    typical = [loo[d]["typical"]["mask_route"]["dice"] for d in datasets]
    worst = [loo[d]["worst"]["mask_route"]["dice"] for d in datasets]

    x = np.arange(len(datasets))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, typical, width, label="typical index")
    ax.bar(x + width / 2, worst, width, label="worst-case index")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylabel("Dice(interpolated middle, real middle)")
    ax.set_title("Mask-domain leave-one-out: shape-based interpolation vs held-out real slice")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_leaveoneout_image_ssim(loo: dict, out_path: Path):
    datasets = list(loo.keys())
    all_vals = [
        loo[d][case]["image_route"][key]
        for d in datasets for case in ("typical", "worst") for key in ("ssim", "naive_avg_ssim_baseline")
    ]
    ylim_top = max(all_vals) * 1.2

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, case in zip(axes, ("typical", "worst")):
        farneback = [loo[d][case]["image_route"]["ssim"] for d in datasets]
        naive = [loo[d][case]["image_route"]["naive_avg_ssim_baseline"] for d in datasets]
        x = np.arange(len(datasets))
        width = 0.35
        ax.bar(x - width / 2, farneback, width, label="Farneback")
        ax.bar(x + width / 2, naive, width, label="naive avg (no flow)")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=20, ha="right")
        ax.set_title(f"{case} index")
        ax.set_ylim(0, ylim_top)
        ax.legend()
    axes[0].set_ylabel("SSIM(interpolated middle, real middle)")
    fig.suptitle("Image-domain leave-one-out: Farneback vs naive averaging baseline")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_markdown_tables(gap_summary: dict, loo: dict, out_path: Path):
    lines = ["# Z-interpolation experiment: summary tables", ""]

    lines += ["## 1. Adjacent real-slice similarity (no interpolation)", "",
              "| dataset | Dice mean | Dice median | Dice min | area_change max |",
              "|---|---|---|---|---|"]
    for d, s in gap_summary.items():
        lines.append(
            f"| {d} | {s['dice']['mean']:.3f} | {s['dice']['median']:.3f} | "
            f"{s['dice']['min']:.3f} | {s['area_change_ratio']['max']:.3f} |"
        )
    lines.append("")

    lines += ["## 2. Mask-domain leave-one-out (shape-based interpolation)", "",
              "| dataset | typical Dice | typical IoU | worst Dice | worst IoU |",
              "|---|---|---|---|---|"]
    for d, r in loo.items():
        t, w = r["typical"]["mask_route"], r["worst"]["mask_route"]
        lines.append(f"| {d} | {t['dice']:.3f} | {t['iou']:.3f} | {w['dice']:.3f} | {w['iou']:.3f} |")
    lines.append("")

    lines += ["## 3. Image-domain leave-one-out: Farneback vs naive-average baseline", "",
              "| dataset | case | Farneback SSIM | naive-avg SSIM | naive wins? |",
              "|---|---|---|---|---|"]
    for d, r in loo.items():
        for case in ("typical", "worst"):
            ir = r[case]["image_route"]
            wins = "yes" if ir["naive_avg_ssim_baseline"] > ir["ssim"] else "no"
            lines.append(f"| {d} | {case} | {ir['ssim']:.3f} | {ir['naive_avg_ssim_baseline']:.3f} | {wins} |")

    out_path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gap_analysis_dir", type=Path, required=True)
    parser.add_argument("--leaveoneout_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gap_summary = load(args.gap_analysis_dir / "all_datasets_summary.json")
    loo = load(args.leaveoneout_dir / "all_datasets_leaveoneout.json")

    plot_adjacent_dice(gap_summary, args.out_dir / "1_adjacent_real_slice_dice.png")
    plot_leaveoneout_mask_dice(loo, args.out_dir / "2_leaveoneout_mask_dice.png")
    plot_leaveoneout_image_ssim(loo, args.out_dir / "3_leaveoneout_image_ssim_vs_naive.png")
    write_markdown_tables(gap_summary, loo, args.out_dir / "SUMMARY_TABLES.md")

    print(f"Wrote summary charts + tables to {args.out_dir}")


if __name__ == "__main__":
    main()
