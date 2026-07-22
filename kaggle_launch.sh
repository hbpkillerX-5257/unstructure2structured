#!/bin/bash
# Launch MidMLP SFT on 2 GPUs (Kaggle T4 x2 or local multi-GPU).
set -euo pipefail
cd "$(dirname "$0")"

GPUS="${GPUS:-2}"
EPOCHS="${EPOCHS:-5}"
MAX_LEN="${MAX_LEN:-3072}"
BATCH="${BATCH:-2}"
ACCUM="${ACCUM:-4}"

echo "Launching on ${GPUS} GPUs | epochs=${EPOCHS} max_length=${MAX_LEN}"

accelerate launch \
  --multi_gpu \
  --num_processes "${GPUS}" \
  --num_machines 1 \
  --mixed_precision fp16 \
  --dynamo_backend no \
  run_on_kaggle.py \
  --epochs "${EPOCHS}" \
  --max-length "${MAX_LEN}" \
  --batch-size "${BATCH}" \
  --grad-accum "${ACCUM}" \
  "$@"
