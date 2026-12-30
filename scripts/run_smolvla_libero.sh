#!/usr/bin/env bash
set -euo pipefail

# End-to-end SmolVLA (0.45B) LA-NS-VLA pipeline on LIBERO-Spatial:
#   1) One-time offline FP64 spectral calibration
#   2) Forward-projected NS-LoRA training + zero-overhead linear merge
#   3) Grafted VLM retention evaluation (VSR@1024, ScienceQA@1024, AI2D@1024, VQAv2@256, CKA)

OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/smolvla_libero_spatial}"
CAL_PATH="${CAL_PATH:-${OUTPUT_ROOT}/calibration/smolvlm_cov_vsr_k512.pt}"
SEED="${SEED:-42}"
STEPS="${STEPS:-20000}"

mkdir -p "$(dirname "${CAL_PATH}")" "${OUTPUT_ROOT}/evals"

# Step 1: Offline spectral calibration (forward-only, no gradients)
if [[ ! -f "${CAL_PATH}" ]]; then
  python -u scripts/calibrate_smolvla.py \
    --dataset HuggingFaceM4/the_cauldron \
    --dataset-config vsr \
    --num-samples 512 \
    --max-tokens-per-layer 65536 \
    --top-k 512 \
    --output "${CAL_PATH}"
fi

# Step 2: Train LA-NS-VLA and export merged LeRobot policy
RUN_DIR="${OUTPUT_ROOT}/la_ns_vla_seed${SEED}"
python -u scripts/train_smolvla_nsvla.py \
  --arm ns_lora \
  --pretrained-policy lerobot/smolvla_base \
  --dataset-repo-id lerobot/libero_spatial_image \
  --calibration-path "${CAL_PATH}" \
  --projector-mode soft \
  --lambda-scale-mode mean_eig \
  --lambda-mode adaptive \
  --lambda-base 0.05 \
  --energy-threshold 0.95 \
  --lora-r 16 \
  --lora-alpha 32.0 \
  --steps "${STEPS}" \
  --batch-size 16 \
  --lr 1e-4 \
  --warmup-steps 500 \
  --bf16 \
  --seed "${SEED}" \
  --output-dir "${RUN_DIR}"

# Step 3: Evaluate VLM semantic retention and spectral intrusion (D_top)
MERGED_CKPT="${RUN_DIR}/final/merged_policy"
python -u scripts/eval_vlm_graft.py \
  --checkpoint "${MERGED_CKPT}" \
  --num-samples 256 \
  --eval-vsr-samples 1024 \
  --vsr-offset 512 \
  --output-json "${OUTPUT_ROOT}/evals/vlm_graft_seed${SEED}.json"

python -u scripts/eval_cauldron_mcq.py \
  --dataset-config scienceqa \
  --num-samples 1024 \
  --checkpoint "la_ns_vla=${MERGED_CKPT}" \
  --output-json "${OUTPUT_ROOT}/evals/mcq_scienceqa_seed${SEED}.json"

python -u scripts/eval_cauldron_mcq.py \
  --dataset-config ai2d \
  --num-samples 1024 \
  --checkpoint "la_ns_vla=${MERGED_CKPT}" \
  --output-json "${OUTPUT_ROOT}/evals/mcq_ai2d_seed${SEED}.json"

python -u scripts/audit_weight_update_spectrum.py \
  --calibration "${CAL_PATH}" \
  --checkpoint "la_ns_vla=${MERGED_CKPT}" \
  --output-json "${OUTPUT_ROOT}/evals/spectral_audit_seed${SEED}.json"
