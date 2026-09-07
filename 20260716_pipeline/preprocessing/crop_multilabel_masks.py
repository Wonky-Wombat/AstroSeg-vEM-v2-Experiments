"""
Crop multilabel masks for dataset_1_mutant and dataset_2_ctrl using the
same crop parameters as the existing cropped_datasets.

dataset_1_mutant:
  source : raw_datasets/dataset_1_mutant/masks_multi_labels/
  crop   : y=[12154:24154], x=[10386:22386]  → 12000×12000
  labels : 0=bg, 1-4=structures

dataset_2_ctrl:
  source : datasets_dendrites_astrocytes/dataset_2_ctrl/masks_multilabel/
  crop   : y=[13472:19472], x=[13733:19733]  → 6000×6000
  labels : 0=bg, 1=astrocyte_001, 2=dendrie_003, 3=dendrite_001,
           4=dendrite_002, 5=dendrite_004, 6=dendrite_006

Output: cropped_datasets/{dataset}/masks_multilabel/

Usage:
    python crop_multilabel_masks.py
"""

import time
from pathlib import Path

import tifffile
from tqdm import tqdm

RAW  = Path("/media/joeylr/Elements/Astrocyte_project_archive/datasets/raw_datasets")
DEND = Path("/media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes")
CROP = Path("/media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets")

CONFIGS = {
    "dataset_1_mutant": {
        "src": RAW / "dataset_1_mutant" / "masks_multi_labels",
        "dst": CROP / "dataset_1_mutant" / "masks_multilabel",
        "y": (12154, 24154),
        "x": (10386, 22386),
    },
    "dataset_2_ctrl": {
        "src": DEND / "dataset_2_ctrl" / "masks_multilabel",
        "dst": CROP / "dataset_2_ctrl" / "masks_multilabel",
        "y": (13472, 19472),
        "x": (13733, 19733),
    },
}


def crop_masks(cfg: dict, ds_name: str):
    src, dst = cfg["src"], cfg["dst"]
    y1, y2 = cfg["y"]
    x1, x2 = cfg["x"]

    tifs = sorted(src.glob("*.tif"))
    if not tifs:
        print(f"  No tif files in {src}")
        return

    dst.mkdir(parents=True, exist_ok=True)
    print(f"  {len(tifs)} masks  →  {dst.relative_to(CROP.parent)}")
    print(f"  crop: y=[{y1}:{y2}], x=[{x1}:{x2}]  → {y2-y1}×{x2-x1} px")

    t0 = time.time()
    for fpath in tqdm(tifs, desc=ds_name, leave=False):
        mask = tifffile.imread(str(fpath))
        cropped = mask[y1:y2, x1:x2]
        tifffile.imwrite(str(dst / fpath.name), cropped)

    print(f"  done in {time.time()-t0:.1f}s  |  output shape: {cropped.shape}")


def main():
    for ds_name, cfg in CONFIGS.items():
        print(f"\n=== {ds_name} ===")
        crop_masks(cfg, ds_name)
    print("\nAll done.")


if __name__ == "__main__":
    main()
