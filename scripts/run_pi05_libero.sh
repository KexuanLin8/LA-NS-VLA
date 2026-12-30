#!/usr/bin/env bash
set -euo pipefail

# End-to-end 3B pi_0.5 (PaliGemma-3B) LA-NS-VLA pipeline on LIBERO-Spatial (single 24 GB GPU):
#   1) One-time offline FP64 spectral calibration across all 126 text-decoder projections
#   2) Forward-projected NS-LoRA training (15k steps, BF16 + gradient checkpointing)
#   3) Layerwise Linear CKA (5-fold) + native PaliGemma VQAv2 evaluation

OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/pi05_libero_spatial}"
CAL_PATH="${CAL_PATH:-${OUTPUT_ROOT}/calibration/pi05_cov_vsr_k256.pt}"
STEPS="${STEPS:-15000}"
LR="${LR:-1e-4}"
SEED="${SEED:-42}"

mkdir -p "$(dirname "${CAL_PATH}")" "${OUTPUT_ROOT}/evals"

# Step 1: Offline spectral calibration across 18 PaliGemma decoder blocks (126 projections)
if [[ ! -f "${CAL_PATH}" ]]; then
  python -u scripts/calibrate_pi05.py \
    --pretrained-policy lerobot/pi05_base \
    --dataset HuggingFaceM4/the_cauldron \
    --dataset-config vsr \
    --num-samples 512 \
    --max-tokens-per-layer 65536 \
    --top-k 256 \
    --output "${CAL_PATH}"
fi

# Step 2: Train LA-NS-VLA on 3B pi_0.5 and export merged policy
RUN_DIR="${OUTPUT_ROOT}/la_ns_vla_${STEPS}steps"
python -u scripts/train_pi05_nsvla.py \
  --arm ns_lora \
  --pretrained-policy lerobot/pi05_base \
  --dataset-repo-id lerobot/libero_spatial_image \
  --calibration-path "${CAL_PATH}" \
  --projector-mode soft \
  --lambda-scale-mode mean_eig \
  --lambda-mode adaptive \
  --lambda-base 0.05 \
  --energy-threshold 0.95 \
  --lora-r 16 \
  --lora-alpha 32.0 \
  --bf16 \
  --gradient-checkpointing \
  --batch-size 8 \
  --grad-accum-steps 2 \
  --steps "${STEPS}" \
  --lr "${LR}" \
  --warmup-steps 1000 \
  --seed "${SEED}" \
  --output-dir "${RUN_DIR}"

# Step 3: Evaluate 5-fold Linear CKA, VSR@1024, and native PaliGemma VQAv2@512
MERGED_CKPT="${RUN_DIR}/final/merged_policy"
python -u scripts/eval_pi05_vlm.py \
  --checkpoint "${MERGED_CKPT}" \
  --eval-refcoco-samples 0 \
  --eval-mmstar-samples 0 \
  --eval-vsr-samples 1024 \
  --eval-cka-samples 32 \
  --eval-cka-folds 5 \
  --output-json "${OUTPUT_ROOT}/evals/pi05_vlm_${STEPS}steps.json"

python -u scripts/eval_pi05_native_vqa.py \
  --checkpoint "${MERGED_CKPT}" \
  --num-samples 512 \
  --output-json "${OUTPUT_ROOT}/evals/pi05_native_vqa_${STEPS}steps.json"
