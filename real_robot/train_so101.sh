#!/usr/bin/env bash
set -euo pipefail

# Train and evaluate all 4 matched SmolVLA regimes on a recorded SO-101 LeRobot dataset:
#   1. la_ns_vla      (LA-NS-VLA, soft, mean_eig, adaptive, tau_0=0.05, gamma=0.95)
#   2. standard_lora  (Standard LoRA, r=16, alpha=32)
#   3. full_ft        (Full text-decoder fine-tuning)
#   4. frozen_vlm     (Frozen VLM backbone, Action Expert only)

DATASET_ROOT="${DATASET_ROOT:-./data/so101_dual_task}"
CAL_PATH="${CAL_PATH:-./outputs/calibration/smolvlm_cov_vqav2_k512.pt}"
OUT_ROOT="${OUT_ROOT:-./outputs/so101}"
STEPS="${STEPS:-10000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-1e-4}"
WARMUP="${WARMUP:-300}"
SEED="${SEED:-42}"

mkdir -p "${OUT_ROOT}/evals"
EVAL_DTYPE=$(python -c "import torch; print('bfloat16' if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else 'float16')")

train_arm() {
  local name="$1"
  local arm="$2"
  shift 2
  local run_dir="${OUT_ROOT}/${name}"
  if [[ -f "${run_dir}/train_summary.json" ]]; then
    echo "[SKIP] ${name} already trained (${run_dir}/train_summary.json exists)."
    return 0
  fi
  python -u scripts/train_smolvla_nsvla.py \
    --arm "${arm}" \
    --dataset-repo-id local/so101_dual_task \
    --dataset-root "${DATASET_ROOT}" \
    --video-backend pyav \
    --cache-jpeg-ram \
    --rename-map '{}' \
    --steps "${STEPS}" \
    --save-freq 5000 \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --lr "${LR}" \
    --warmup-steps "${WARMUP}" \
    --seed "${SEED}" \
    --bf16 \
    --output-dir "${run_dir}" \
    "$@"
}

train_arm "la_ns_vla" "ns_lora" \
  --calibration-path "${CAL_PATH}" \
  --projector-mode soft \
  --lambda-scale-mode mean_eig \
  --lambda-mode adaptive \
  --lambda-base 0.05 \
  --energy-threshold 0.95 \
  --lora-r 16 --lora-alpha 32.0

train_arm "standard_lora" "standard_lora" --lora-r 16 --lora-alpha 32.0
train_arm "full_ft" "full_ft"
train_arm "frozen_vlm" "frozen_vlm"

CKPT_ARGS=(
  --checkpoint "frozen_vlm=${OUT_ROOT}/frozen_vlm/final/merged_policy"
  --checkpoint "full_ft=${OUT_ROOT}/full_ft/final/merged_policy"
  --checkpoint "standard_lora=${OUT_ROOT}/standard_lora/final/merged_policy"
  --checkpoint "la_ns_vla=${OUT_ROOT}/la_ns_vla/final/merged_policy"
)

python -u scripts/audit_weight_update_spectrum.py \
  --calibration "${CAL_PATH}" \
  "${CKPT_ARGS[@]}" \
  --output-json "${OUT_ROOT}/evals/spectral_audit_so101.json"

python -u real_robot/eval_tabletop_vqa.py \
  --dtype "${EVAL_DTYPE}" \
  --dataset-root "${DATASET_ROOT}" \
  "${CKPT_ARGS[@]}" \
  --output-json "${OUT_ROOT}/evals/tabletop_vqa_so101.json"

for cfg in scienceqa ai2d; do
  python -u scripts/eval_cauldron_mcq.py \
    --dtype "${EVAL_DTYPE}" \
    --dataset-config "${cfg}" \
    --num-samples 1024 \
    --batch-size 8 \
    "${CKPT_ARGS[@]}" \
    --output-json "${OUT_ROOT}/evals/mcq_${cfg}_1024_so101.json"
done
