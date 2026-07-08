#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_NAME="${CONFIG_NAME:-train_unet_mit_b2}"
EXTRA_ARGS=("$@")
if [[ $# -gt 0 && "${1}" != -* ]]; then
  CONFIG_NAME="$1"
  EXTRA_ARGS=("${@:2}")
fi

python -u "${PROJECT_ROOT}/src/segmentation/train.py" --config-name "${CONFIG_NAME}" "${EXTRA_ARGS[@]}"
