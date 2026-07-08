"""
Intensity histogram: masked regions vs background for all 4 datasets.

Samples N slices per dataset to keep runtime manageable.

Usage:
    python intensity_histogram.py
    python intensity_histogram.py --n-slices 10 --output vis_out/hist.png
"""

import argparse
import csv
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from tqdm import tqdm

BASE = Path("/home/joeylr/datasets")

DATASETS = {
    "dataset_1_mutant": {"label_names": {1: "astrocyte", 2: "dendrites", 3: "dendrites", 4: "dendrites"}},
    "dataset_2_ctrl":   {"label_names": {1: "astrocyte", 5: "dendrites", 6: "dendrites"}},
    "dataset_3_ctrl":   {"label_names": {1: "astrocyte"}},
    "dataset_4_mutant": {"label_names": {1: "astrocyte"}},
}


def sample_slices(image_dir, mask_dir, n):
    imgs = sorted(image_dir.glob("*.tif"))
    msks = sorted(mask_dir.glob("*.tif"))
    pairs = list(zip(imgs, msks))
    step = max(1, len(pairs) // n)
    return pairs[::step][:n]


def _process_slice(args):
    img_path, msk_path, downsample = args
    img = tifffile.imread(str(img_path)).astype(np.float32)[::downsample, ::downsample]
    msk = tifffile.imread(str(msk_path))[::downsample, ::downsample]
    valid = img > 5
    result = {}
    for label in np.unique(msk):
        vals = img[(msk == label) & valid]
        if len(vals) == 0:
            continue
        if len(vals) > 200_000:
            vals = np.random.choice(vals, 200_000, replace=False)
        result[int(label)] = vals
    return result


def collect_pixels(image_dir, mask_dir, n_slices, downsample=8, n_workers=4):
    pairs = sample_slices(image_dir, mask_dir, n_slices)
    tasks = [(img, msk, downsample) for img, msk in pairs]
    pixels = {}

    with Pool(processes=n_workers) as pool:
        for result in tqdm(pool.imap(_process_slice, tasks), total=len(tasks), desc="slices", leave=False):
            for lbl, vals in result.items():
                pixels.setdefault(lbl, []).append(vals)

    return {lbl: np.concatenate(arrs) for lbl, arrs in pixels.items()}


def merge_by_display_name(pixels, label_names):
    """Merge pixel arrays that share the same display name (e.g. multiple dendrite labels)."""
    merged = {}
    for lbl, vals in pixels.items():
        name = label_names.get(lbl, f"label_{lbl}" if lbl > 0 else "background")
        merged.setdefault(name, []).append(vals)
    return {name: np.concatenate(arrs) for name, arrs in merged.items()}


def load_csv(csv_path: Path):
    """Read a hist_*.csv back into (hist_data, centers). Ignores comment rows."""
    centers_list, data = [], {}
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        names = header[1:]  # skip 'intensity' column
        for row in reader:
            if not row or row[0].startswith("#") or row[0] == "":
                continue
            centers_list.append(float(row[0]))
            for i, name in enumerate(names):
                data.setdefault(name, []).append(float(row[i + 1]))
    centers = np.array(centers_list)
    hist_data = {name: np.array(vals) for name, vals in data.items()}
    return hist_data, centers


def find_threshold(hist_data: dict, centers: np.ndarray) -> int:
    """Otsu's method on combined pixel distribution (background vs signal)."""
    # merge all categories into one unnormalized histogram
    combined = np.zeros(len(centers))
    for counts in hist_data.values():
        combined += counts

    total = combined.sum()
    best_thresh, best_var = centers[0], -1.0
    sum_total = np.sum(centers * combined)
    sum_bg, w_bg = 0.0, 0.0

    for i, t in enumerate(centers):
        w_bg += combined[i]
        w_fg = total - w_bg
        if w_bg == 0 or w_fg == 0:
            continue
        sum_bg += centers[i] * combined[i]
        mean_bg = sum_bg / w_bg
        mean_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = t

    return int(best_thresh)


def _plot_and_save(ds_name, hist_data, centers, out_dir, order, color_map, downsample_factor):
    alpha_map = {"background": 0.5, "astrocyte": 0.7, "dendrites": 0.7}

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(f"{ds_name}  |  downsample ×{downsample_factor}", fontsize=11)

    for name in order:
        if name not in hist_data:
            continue
        counts = hist_data[name]
        ax.plot(centers, counts, color=color_map[name], alpha=alpha_map[name], label=name, linewidth=1.5)
        ax.fill_between(centers, counts, color=color_map[name], alpha=0.2)

    thresh = find_threshold(hist_data, centers)
    print(f"  auto threshold → {thresh}")

    bin_width = centers[1] - centers[0]

    def retention_from_density(counts, t):
        total = np.sum(counts) * bin_width
        kept  = np.sum(counts[centers >= t]) * bin_width
        return 100.0 * kept / total if total > 0 else 0.0

    ax.axvline(thresh, color="black", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.axvspan(0, thresh, color="red", alpha=0.06)

    # build annotation and place it below the x-axis via figtext
    lines = [f"threshold = {thresh}"]
    for name in order:
        if name not in hist_data:
            continue
        pct = retention_from_density(hist_data[name], thresh)
        lines.append(f"  {name}: {pct:.0f}% kept")
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 255)
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    fig.text(0.5, -0.04, "  ".join(lines), ha="center", va="top", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

    out_png = out_dir / f"hist_{ds_name}.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_png}")


def save_csv(hist_data: dict, bins: int, out_path: Path):
    """Save histogram counts and bin edges to CSV."""
    edges = np.linspace(0, 255, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    rows = []
    header = ["intensity"] + list(hist_data.keys())
    for i, center in enumerate(centers):
        row = [f"{center:.2f}"] + [f"{hist_data[name][i]:.6f}" for name in hist_data]
        rows.append(row)

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-slices", type=int, default=200, help="Slices to sample per dataset (default: 5)")
    parser.add_argument("--output", default=None, help="Output directory (default: auto-generated with date and run info)")
    parser.add_argument("--bins", type=int, default=128)
    parser.add_argument("--downsample", type=int, default=10, help="Spatial downsample factor (default: 10)")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes (default: 1)")
    parser.add_argument("--multilabel", action="store_true", help="Use masks_multilabel/ instead of masks/")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), default=None,
                        help="Single dataset to process (default: all)")
    parser.add_argument("--from-csv", metavar="DIR",
                        help="Skip pixel collection; regenerate plots from hist_*.csv files in DIR")
    args = parser.parse_args()

    color_bg        = "#aaaaaa"
    color_astrocyte = "#2196F3"
    color_dendrite  = "#FF5722"
    color_map = {"background": color_bg, "astrocyte": color_astrocyte, "dendrites": color_dendrite}
    order     = ["background", "astrocyte", "dendrites"]

    if args.from_csv:
        csv_dir = Path(args.from_csv)
        out_dir = Path(args.output) if args.output else csv_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_files = sorted(csv_dir.glob("hist_*.csv"))
        if not csv_files:
            print(f"No hist_*.csv files found in {csv_dir}")
            return
        for csv_path in csv_files:
            ds_name = csv_path.stem[len("hist_"):]
            print(f"Plotting from {csv_path.name} ...")
            hist_data, centers = load_csv(csv_path)
            _plot_and_save(ds_name, hist_data, centers, out_dir, order, color_map, args.downsample)
        return

    date_str   = datetime.now().strftime("%Y%m%d")
    mask_type  = "multilabel" if args.multilabel else "masks"
    ds_tag     = args.dataset if args.dataset else "all"
    out_dir    = Path(args.output) if args.output else Path(f"/home/joeylr/AstroSeg-vEM-v2-Experiments/2026060625_data_preprocessing/vis_out/{date_str}_hist_{ds_tag}_{mask_type}_ds{args.downsample}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output → {out_dir}")

    datasets = {args.dataset: DATASETS[args.dataset]} if args.dataset else DATASETS

    for ds_name, meta in datasets.items():
        print(f"\n=== {ds_name} ===")

        image_dir = BASE / ds_name / "images"
        mask_dir  = BASE / ds_name / ("masks_multilabel" if args.multilabel else "masks")

        pixels = collect_pixels(image_dir, mask_dir, args.n_slices, downsample=args.downsample, n_workers=args.workers)

        # merge dendrite labels into one display group
        label_names_with_bg = {0: "background", **meta["label_names"]}
        merged = merge_by_display_name(pixels, label_names_with_bg)

        edges   = np.linspace(0, 255, args.bins + 1)
        centers = (edges[:-1] + edges[1:]) / 2

        hist_data = {}
        for name in order:
            if name not in merged:
                continue
            counts, _ = np.histogram(merged[name], bins=edges, density=True)
            hist_data[name] = counts

        _plot_and_save(ds_name, hist_data, centers, out_dir, order, color_map, args.downsample)

        thresh = find_threshold(hist_data, centers)
        out_csv = out_dir / f"hist_{ds_name}.csv"
        save_csv(hist_data, args.bins, out_csv)
        with open(out_csv, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([])
            w.writerow(["# auto_threshold", thresh])
        print(f"Saved → {out_csv}")


if __name__ == "__main__":
    main()
