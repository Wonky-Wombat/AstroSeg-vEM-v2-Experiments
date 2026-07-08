# -*- coding: utf-8 -*-
"""
Convert PyReconstruct .jser files to TIFF label masks.

Original author: Gwang-Jin Jeong, Ultrastructural imaging lab, KBRI

Usage – dataset_2_ctrl (MFF jser with dendrites):
    python jser2mask.py \
        -i /media/joeylr/Elements/Astrocyte_project_archive/datasets_dendrites_astrocytes/dataset_2_ctrl \
        -f MFF_Ctrl_align_25.07.03.jser \
        -W 26644 -H 29303

Output goes to {input_dir}/masks_multilabel/ (existing masks/ folder is untouched).

Label assignment (alphabetical order of contour names → label index):
    1  astrocyte_001
    2  dendrie_003   (note: typo in original annotation)
    3  dendrite_001
    4  dendrite_002
    5  dendrite_004
    6  dendrite_006
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import tifffile as tiff


def jser2sections(input_dir, input_name):
    input_file = os.path.join(input_dir, input_name)
    try:
        with open(input_file, 'r') as f:
            data = json.load(f)
            return data.get("sections", [])
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading file {input_file}: {e}")
        return []


def get_sorted_contours_from_sections(sections_data):
    contours_set = set()
    for section_data in sections_data:
        contours_set.update(section_data.get("contours", {}).keys())
    return sorted(list(contours_set))


def create_masks(input_dir, input_fname, img_width, img_height, flip_vertical=True):
    sections_data = jser2sections(input_dir, input_fname)
    if not sections_data:
        print("No sections found. Exiting.")
        return

    output_dir = os.path.join(input_dir, "masks_multilabel")
    os.makedirs(output_dir, exist_ok=True)

    contours_list = get_sorted_contours_from_sections(sections_data)
    print(f"Contour → label mapping:")
    for i, name in enumerate(contours_list, 1):
        print(f"  {i}: {name}")

    mask = np.zeros((img_height, img_width), dtype=np.uint8)
    start_total = time.time()

    for s_idx, section_data in enumerate(sections_data):
        start_section = time.time()

        mag = section_data.get('mag')
        contours = section_data.get('contours')
        mask.fill(0)

        if not contours or mag is None:
            print(f"Skipping section {s_idx} (missing contours or mag).")
            tiff.imwrite(os.path.join(output_dir, f"mask_{s_idx+1:03d}.tif"), mask)
            continue

        for contour_name, traces in contours.items():
            try:
                object_id = contours_list.index(contour_name) + 1
            except ValueError:
                print(f"Warning: contour '{contour_name}' not in sorted list, skipping.")
                continue

            for trace in traces:
                x = np.array(trace[0]) / mag
                y = np.array(trace[1]) / mag

                if flip_vertical:
                    y = img_height - y

                coords = np.vstack((x, y)).T
                coords[:, 0] = np.clip(coords[:, 0], 0, img_width - 1)
                coords[:, 1] = np.clip(coords[:, 1], 0, img_height - 1)

                pts = coords.astype(np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(mask, [pts], int(object_id))

        output_file = os.path.join(output_dir, f"mask_{s_idx+1:03d}.tif")
        tiff.imwrite(output_file, mask)
        elapsed = time.time() - start_section
        print(f"Section {s_idx+1:03d} done in {elapsed:.2f}s")

    print(f"\nTotal: {time.time() - start_total:.1f}s  |  Output: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create TIFF masks from .jser contour data.")
    parser.add_argument("-i", "--input_dir",   required=True, help="Directory containing the .jser file.")
    parser.add_argument("-f", "--input_fname", required=True, help="Name of the .jser file.")
    parser.add_argument("-W", "--width",  type=int, required=True, help="Mask width in pixels.")
    parser.add_argument("-H", "--height", type=int, required=True, help="Mask height in pixels.")
    parser.add_argument("--no-flip", action="store_true", help="Disable vertical y-flip (default: flip on).")
    args = parser.parse_args()

    create_masks(
        input_dir=args.input_dir,
        input_fname=args.input_fname,
        img_width=args.width,
        img_height=args.height,
        flip_vertical=not args.no_flip,
    )