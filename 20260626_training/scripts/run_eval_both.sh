#!/usr/bin/env bash
set -euo pipefail

DATE_TAG="$(date +%Y%m%d)"
PROJECT_ROOT="/home/joeylr/AstroSeg-vEM-v2-Experiments/20260626_training"
EVAL_PY="${PROJECT_ROOT}/src/segmentation/evaluation.py"
MODEL_PATH="${PROJECT_ROOT}/checkpoints/unet_mit_b2_unet_mit_b2_ps224_bs64_lr6e-05_20260629_034326/segformer_unet_mit_b2_epoch13_dice0.8822_2d.pth"
DATA_ROOT="/media/joeylr/Joeylr/datasets"
OUT_ROOT="/media/joeylr/Joeylr/AstroSeg-vEm-v2-Archive"

MODEL_BASENAME="$(basename "${MODEL_PATH}")"
if [[ "${MODEL_BASENAME}" =~ epoch([0-9]+) ]]; then
  EPOCH_TAG="epoch${BASH_REMATCH[1]}"
else
  echo "ERROR: could not parse epoch number from MODEL_PATH: ${MODEL_PATH}" >&2
  exit 1
fi

# Training-run tag from the checkpoint's parent dir name, e.g. "..._20260629_034326" -> "20260629_034326".
# Archive layout is ${OUT_ROOT}/${RUN_TAG}/{checkpoints,eval_...}/ (see [[prediction-results-archive]] memory).
CKPT_DIRNAME="$(basename "$(dirname "${MODEL_PATH}")")"
if [[ "${CKPT_DIRNAME}" =~ ([0-9]{8}_[0-9]{6})$ ]]; then
  RUN_TAG="${BASH_REMATCH[1]}"
else
  echo "ERROR: could not parse run timestamp from checkpoint dir: ${CKPT_DIRNAME}" >&2
  exit 1
fi

DATASETS=(
  "dataset_1_mutant"
  "dataset_2_ctrl"
)

for DS in "${DATASETS[@]}"; do
  OUT_DIR="${OUT_ROOT}/${RUN_TAG}/eval_${DS}_${EPOCH_TAG}_${DATE_TAG}"
  mkdir -p "${OUT_DIR}"

  python -u "${EVAL_PY}" \
    --model_arch unet \
    --model_path "${MODEL_PATH}" \
    --data_dir "${DATA_ROOT}/${DS}" \
    --image_subdir images \
    --mask_subdir masks_multilabel \
    --multilabel \
    --out_dir "${OUT_DIR}" \
    --encoder_name mit_b2 \
    --patch_size 224 \
    --batch_size 32 \
    --overlap 0.5 \
    --device cuda \
    --csv_out "${OUT_DIR}/metrics_${DATE_TAG}.csv"
done
