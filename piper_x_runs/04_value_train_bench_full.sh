#!/usr/bin/env bash
# Pi*0.6 value 训练冒烟脚本: 200 steps, 全量微调 SigLIP + Gemma + value head。
set -euo pipefail

cd "$(dirname "$0")"
source ./env.sh
cd "$EVO_RL_ROOT"

VALUE_MODEL_ARGS=(
  --value.freeze_vision_encoder="$VALUE_FREEZE_VISION_ENCODER"
  --value.freeze_language_model="$VALUE_FREEZE_LANGUAGE_MODEL"
  --value.use_gradient_checkpointing="$VALUE_USE_GRADIENT_CHECKPOINTING"
)

if [ -d "$VALUE_BENCH_OUTPUT_DIR" ]; then
  if [ -e "$VALUE_BENCH_OUTPUT_DIR/checkpoints/last" ]; then
    echo ">>> 冒烟训练 checkpoint 已存在: $VALUE_BENCH_OUTPUT_DIR/checkpoints/last"
    echo "    要重新跑请先改 VALUE_BENCH_OUTPUT_DIR。"
    exit 0
  fi
  echo "!!! 输出目录已存在但没有 checkpoints/last: $VALUE_BENCH_OUTPUT_DIR"
  echo "    这可能是半截输出。请换 VALUE_BENCH_OUTPUT_DIR, 或手动检查后处理旧目录。"
  exit 1
fi

echo ">>> Value train bench"
echo "    dataset: $DATASET_ROOT"
echo "    output:  $VALUE_BENCH_OUTPUT_DIR"
echo "    steps:   $VALUE_BENCH_STEPS"

"$PYTHON_BIN" -m lerobot.scripts.lerobot_value_train \
  --dataset.repo_id="$HF_REPO" \
  --dataset.root="$DATASET_ROOT" \
  --value.type=pistar06 \
  --value.vision_repo_id="$VALUE_VISION_REPO_ID" \
  --value.language_repo_id="$VALUE_LANGUAGE_REPO_ID" \
  --value.device="$VALUE_DEVICE" \
  --value.dtype="$VALUE_DTYPE" \
  "${VALUE_MODEL_ARGS[@]}" \
  --value.push_to_hub=false \
  --targets.success_field=episode_success \
  --targets.default_success=failure \
  --targets.c_fail_coef=1.0 \
  --batch_size="$VALUE_BATCH_SIZE" \
  --steps="$VALUE_BENCH_STEPS" \
  --num_workers="$VALUE_NUM_WORKERS" \
  --save_freq="$VALUE_BENCH_SAVE_FREQ" \
  --log_freq="$VALUE_BENCH_LOG_FREQ" \
  --seed="$VALUE_SEED" \
  --output_dir="$VALUE_BENCH_OUTPUT_DIR"
