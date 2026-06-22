#!/usr/bin/env bash
# Full Pi*0.6 value training with WandB logging, bounded to 2026-06-18 10:00 EDT.
set -euo pipefail

cd "$(dirname "$0")"
source ./env.sh
cd "$EVO_RL_ROOT"

TARGET_TIME_ISO="2026-06-18T10:00:00-04:00"
OUTPUT_DIR="${VALUE_WANDB_OUTPUT_DIR:-outputs/value_train/pickup_round1_300_pistar06_full_until_20260618_1000}"
JOB_NAME="${VALUE_WANDB_JOB_NAME:-pickup_round1_300_pistar06_full_until_20260618_1000}"
WANDB_PROJECT="${WANDB_PROJECT:-evo-rl-piperx}"
WANDB_MODE="${WANDB_MODE:-offline}"
STEPS="${VALUE_UNTIL_STEPS:-1000000}"
SAVE_FREQ="${VALUE_WANDB_SAVE_FREQ:-1000}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SECONDS_LEFT="$("$PYTHON_BIN" - <<'PY'
from datetime import datetime
from zoneinfo import ZoneInfo

target = datetime.fromisoformat("2026-06-18T10:00:00-04:00")
now = datetime.now(ZoneInfo("America/New_York"))
seconds = int((target - now).total_seconds())
print(max(seconds, 1))
PY
)"

if [ -d "$OUTPUT_DIR" ]; then
  echo "!!! Output directory already exists: $OUTPUT_DIR"
  echo "    Use --resume manually, or move/change the output directory."
  exit 1
fi

echo ">>> Full value train with WandB"
echo "    target stop: $TARGET_TIME_ISO"
echo "    timeout_s:   $SECONDS_LEFT"
echo "    wandb:       project=$WANDB_PROJECT mode=$WANDB_MODE"
echo "    output:      $OUTPUT_DIR"
echo "    batch_size:  $VALUE_BATCH_SIZE"
echo "    save_freq:   $SAVE_FREQ"
echo "    grad_ckpt:   $VALUE_USE_GRADIENT_CHECKPOINTING"

timeout --signal=TERM --kill-after=120s "$SECONDS_LEFT" \
  "$PYTHON_BIN" -m lerobot.scripts.lerobot_value_train \
    --dataset.repo_id="$HF_REPO" \
    --dataset.root="$DATASET_ROOT" \
    --value.type=pistar06 \
    --value.vision_repo_id="$VALUE_VISION_REPO_ID" \
    --value.language_repo_id="$VALUE_LANGUAGE_REPO_ID" \
    --value.device="$VALUE_DEVICE" \
    --value.dtype="$VALUE_DTYPE" \
    --value.freeze_vision_encoder="$VALUE_FREEZE_VISION_ENCODER" \
    --value.freeze_language_model="$VALUE_FREEZE_LANGUAGE_MODEL" \
    --value.use_gradient_checkpointing="$VALUE_USE_GRADIENT_CHECKPOINTING" \
    --value.push_to_hub=false \
    --targets.success_field=episode_success \
    --targets.default_success=failure \
    --targets.c_fail_coef=1.0 \
    --batch_size="$VALUE_BATCH_SIZE" \
    --steps="$STEPS" \
    --num_workers="$VALUE_NUM_WORKERS" \
    --save_freq="$SAVE_FREQ" \
    --log_freq="$VALUE_LOG_FREQ" \
    --seed="$VALUE_SEED" \
    --output_dir="$OUTPUT_DIR" \
    --job_name="$JOB_NAME" \
    --wandb.enable=true \
    --wandb.project="$WANDB_PROJECT" \
    --wandb.mode="$WANDB_MODE" \
    --wandb.disable_artifact=false
