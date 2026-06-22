#!/usr/bin/env bash
# 第 7 步:ACP 策略训练 —— 用 value-infer 写好的 indicator 列训练优势条件化策略。
# ⚠️  策略必须支持文本/task 输入(smolvla / pi05 等);act/diffusion 不支持 ACP。
# indicator_field 自动从 VALUE_INFER_TAG 构造，需和第 6 步一致。
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
cd "$EVO_RL_ROOT"

TAG="${VALUE_INFER_TAG:-round1}"
INDICATOR_FIELD="complementary_info.acp_indicator_$TAG"
OUTPUT_DIR="${POLICY_TRAIN_OUTPUT_DIR:-outputs/train/piperx_acp_$TAG}"
POLICY_TYPE="${POLICY_TYPE:-smolvla}"
POLICY_PATH="${POLICY_PRETRAINED_PATH:-lerobot/smolvla_base}"
STEPS="${POLICY_TRAIN_STEPS:-20000}"
BATCH_SIZE="${POLICY_TRAIN_BATCH_SIZE:-8}"
SAVE_FREQ="${POLICY_TRAIN_SAVE_FREQ:-5000}"
LOG_FREQ="${POLICY_TRAIN_LOG_FREQ:-200}"
DROPOUT="${POLICY_TRAIN_DROPOUT_PROB:-0.1}"

if [ -d "$OUTPUT_DIR/checkpoints/last" ]; then
  echo ">>> checkpoint 已存在: $OUTPUT_DIR/checkpoints/last"
  echo "    要重跑请先改 POLICY_TRAIN_OUTPUT_DIR，或手动删除旧目录。"
  exit 0
fi

echo ">>> ACP 策略训练"
echo "    dataset:         $HF_REPO  ($DATASET_ROOT)"
echo "    policy type:     $POLICY_TYPE  pretrained: $POLICY_PATH"
echo "    indicator_field: $INDICATOR_FIELD"
echo "    steps:           $STEPS  batch: $BATCH_SIZE  dropout: $DROPOUT"
echo "    output:          $OUTPUT_DIR"

"$PYTHON_BIN" -m lerobot.scripts.lerobot_train \
  --policy.type="$POLICY_TYPE" \
  --policy.path="$POLICY_PATH" \
  --policy.device="$VALUE_DEVICE" \
  --policy.push_to_hub=false \
  --dataset.repo_id="$HF_REPO" \
  --dataset.root="$DATASET_ROOT" \
  --acp.enable=true \
  --acp.indicator_field="$INDICATOR_FIELD" \
  --acp.indicator_dropout_prob="$DROPOUT" \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --num_workers="$VALUE_NUM_WORKERS" \
  --save_freq="$SAVE_FREQ" \
  --log_freq="$LOG_FREQ" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="piperx_acp_$TAG" \
  --wandb.enable=false

echo ">>> 策略训练完成。checkpoint: $OUTPUT_DIR/checkpoints/last/pretrained_model"
echo "    下一步: POLICY_PATH=$OUTPUT_DIR/checkpoints/last/pretrained_model bash 08_rollout_round2_hil.sh"
