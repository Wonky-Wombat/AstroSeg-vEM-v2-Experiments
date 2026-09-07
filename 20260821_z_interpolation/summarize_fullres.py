#!/usr/bin/env python
"""Summarize the full-resolution leave-one-out validation (all 8 cases:
4 datasets x typical/worst), mirroring summarize_results.py's ds10 charts
so the two are directly comparable side by side.

Usage:
    conda run -n astro python summarize_fullres.py \\
        --fullres_json /media/joeylr/Joeylr/z_interpolation_experiments/20260821_fullres/all_datasets_fullres_leaveoneout.json \\
        --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_summary
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_mask_dice(results: dict, out_path: Path):
    datasets = list(results.keys())
    typical = [results[d]["typical"]["mask_route"]["dice"] for d in datasets]
    worst = [results[d]["worst"]["mask_route"]["dice"] for d in datasets]

    x = np.arange(len(datasets))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, typical, width, label="typical index")
    ax.bar(x + width / 2, worst, width, label="worst-case index")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylabel("Dice(interpolated middle, real middle)")
    ax.set_title("[FULL RESOLUTION] Mask-domain leave-one-out")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_image_ssim(results: dict, out_path: Path):
    datasets = list(results.keys())
    all_vals = [
        results[d][case]["image_route"][key]
        for d in datasets for case in ("typical", "worst") for key in ("ssim", "naive_avg_ssim_baseline")
    ]
    ylim_top = max(all_vals) * 1.2

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, case in zip(axes, ("typical", "worst")):
        farneback = [results[d][case]["image_route"]["ssim"] for d in datasets]
        naive = [results[d][case]["image_route"]["naive_avg_ssim_baseline"] for d in datasets]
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
    fig.suptitle("[FULL RESOLUTION] Image-domain leave-one-out: Farneback vs naive averaging baseline")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_markdown(results: dict, out_path: Path):
    lines = ["# Full-resolution leave-one-out summary", "",
             "| dataset | case | mask Dice | Farneback SSIM | naive-avg SSIM | naive wins? |",
             "|---|---|---|---|---|---|"]
    n_naive_wins = 0
    n_total = 0
    for d, r in results.items():
        for case in ("typical", "worst"):
            mr, ir = r[case]["mask_route"], r[case]["image_route"]
            wins = ir["naive_avg_ssim_baseline"] > ir["ssim"]
            n_total += 1
            n_naive_wins += int(wins)
            lines.append(
                f"| {d} | {case} | {mr['dice']:.3f} | {ir['ssim']:.3f} | "
                f"{ir['naive_avg_ssim_baseline']:.3f} | {'yes' if wins else 'no'} |"
            )
    lines.append("")
    lines.append(f"Naive averaging beats Farneback in {n_naive_wins}/{n_total} cases at full resolution "
                  f"(vs 8/8 at ds10 downsampling).")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fullres_json", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.fullres_json.read_text())

    plot_mask_dice(results, args.out_dir / "4_fullres_mask_dice.png")
    plot_image_ssim(results, args.out_dir / "5_fullres_image_ssim_vs_naive.png")
    write_markdown(results, args.out_dir / "FULLRES_SUMMARY_TABLE.md")
    print(f"Wrote full-resolution summary charts + table to {args.out_dir}")


if __name__ == "__main__":
    main()
