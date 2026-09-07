#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Source: cropped/aligned datasets
BASE_DIR="${BASE_DIR:-/home/joeylr/datasets}"
# Destination: where patches are written
OUT_BASE="${OUT_BASE:-/media/joeylr/Elements/Astrocyte_project_archive/datasets/vEM_v2_patches_224}"
PATCH_GEN="${PATCH_GEN:-${PROJECT_ROOT}/src/datasets/patch_generation.py}"

PATCH_SIZE="${PATCH_SIZE:-224}"
PATCHES_PER_IMAGE="${PATCHES_PER_IMAGE:-400}"
FG_SAMPLE_PROB="${FG_SAMPLE_PROB:-0.3}"

# dataset -> mask subfolder (multilabel for ds1 and ds2)
declare -A MASK_DIRS=(
  ["dataset_1_mutant"]="masks_multilabel"
  ["dataset_2_ctrl"]="masks_multilabel"
  ["dataset_3_ctrl"]="masks"
  ["dataset_4_mutant"]="masks"
)

for ds in "${!MASK_DIRS[@]}"; do
  img_dir="${BASE_DIR}/${ds}/images"
  mask_sub="${MASK_DIRS[$ds]}"
  mask_dir="${BASE_DIR}/${ds}/${mask_sub}"
  out_dir="${OUT_BASE}/${ds}_patches_${PATCH_SIZE}"

  if [[ ! -d "$img_dir" ]]; then
    echo "Skipping ${ds}: missing images dir ${img_dir}"
    continue
  fi

  mask_arg=(--mask_dir none)
  if [[ -d "$mask_dir" ]]; then
    mask_arg=(--mask_dir "$mask_dir")
  fi

  echo "Generating patches for ${ds} (masks: ${mask_sub}) -> ${out_dir}"
  python "$PATCH_GEN" \
    --image_dir "$img_dir" \
    "${mask_arg[@]}" \
    --out_dir "$out_dir" \
    --patch_size "$PATCH_SIZE" \
    --patches_per_image "$PATCHES_PER_IMAGE" \
    --fg_sample_prob "$FG_SAMPLE_PROB" \
    "${extra_args[@]}"
done
