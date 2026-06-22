#!/usr/bin/env bash
# 第 6 步:价值推理回写 —— 把 value/advantage/acp_indicator 三列写回数据集。
# 自动备份数据集后再原地修改 parquet。
# TAG(如 round1)用于列名后缀,和第 5 步训练的 output_dir 对应。
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
cd "$EVO_RL_ROOT"

TAG="${VALUE_INFER_TAG:-round1}"
CHECKPOINT_PATH="${VALUE_INFER_CHECKPOINT_PATH:-$VALUE_OUTPUT_DIR/checkpoints}"
BATCH_SIZE="${VALUE_INFER_BATCH_SIZE:-64}"
N_STEP="${VALUE_INFER_N_STEP:-50}"
POSITIVE_RATIO="${VALUE_INFER_POSITIVE_RATIO:-0.3}"

# --- 自动备份(原地改 parquet 前保留一份快照)---
BACKUP_DIR="${DATASET_ROOT}_backup_${TAG}_$(date +%Y%m%d_%H%M%S)"
echo ">>> 备份数据集: $DATASET_ROOT"
echo "           → $BACKUP_DIR"
cp -r "$DATASET_ROOT" "$BACKUP_DIR"
echo "    备份完成。"

echo ">>> Value infer"
echo "    dataset:    $HF_REPO  ($DATASET_ROOT)"
echo "    checkpoint: $CHECKPOINT_PATH"
echo "    TAG:        $TAG  → 列名 complementary_info.{value,advantage,acp_indicator}_$TAG"

"$PYTHON_BIN" -m lerobot.scripts.lerobot_value_infer \
  --dataset.repo_id="$HF_REPO" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.success_field=episode_success \
  --dataset.default_success=failure \
  --inference.checkpoint_path="$CHECKPOINT_PATH" \
  --inference.checkpoint_ref=last \
  --runtime.device="$VALUE_DEVICE" \
  --runtime.batch_size="$BATCH_SIZE" \
  --runtime.num_workers="$VALUE_NUM_WORKERS" \
  --acp.enable=true \
  --acp.n_step="$N_STEP" \
  --acp.positive_ratio="$POSITIVE_RATIO" \
  --acp.force_intervention_positive=true \
  --acp.c_fail_coef=1.0 \
  --acp.intervention_field=complementary_info.is_intervention \
  --acp.value_field="complementary_info.value_$TAG" \
  --acp.advantage_field="complementary_info.advantage_$TAG" \
  --acp.indicator_field="complementary_info.acp_indicator_$TAG" \
  --seed="$VALUE_SEED"

echo ">>> 完成。数据集新增列: complementary_info.{value,advantage,acp_indicator}_$TAG"
echo "    下一步训练策略时 --acp.indicator_field=complementary_info.acp_indicator_$TAG"
