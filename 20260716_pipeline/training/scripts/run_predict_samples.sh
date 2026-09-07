#!/usr/bin/env bash
# Run sliding-window inference on 5 evenly-spaced slices from ds1 & ds2.
# Usage: bash scripts/run_predict_samples.sh [path/to/checkpoint.pth]

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CHECKPOINT="${1:-${PROJECT_ROOT}/checkpoints/unet_mit_b2_unet_mit_b2_ps224_bs64_lr6e-05_20260626_132645/segformer_unet_mit_b2_epoch05_dice0.7099_2d.pth}"
OUT_DIR="${PROJECT_ROOT}/vis_out/predict_samples"

echo "Checkpoint: ${CHECKPOINT}"
echo "Output:     ${OUT_DIR}"

python -u "${PROJECT_ROOT}/src/segmentation/predict_samples.py" \
    --checkpoint "${CHECKPOINT}" \
    --out_dir    "${OUT_DIR}" \
    --n_slices   5 \
    --patch_size 224 \
    --overlap    0.5 \
    --batch_size 32 \
    --device     cuda
