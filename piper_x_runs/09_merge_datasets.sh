#!/usr/bin/env bash
# 第 9 步:合并多轮数据集 —— rollout 采完 round2 后，合并 round1+round2 为下一轮训练集。
# 用法:
#   bash 09_merge_datasets.sh                        # 用 env.sh 默认值
#   MERGE_SOURCE_REPO_IDS="fmc3/r1 fmc3/r2 fmc3/r3" MERGE_REPO_ID=fmc3/merged bash 09_merge_datasets.sh
#
# ⚠️  --root 是所有数据集(含输出)共享的父目录。
#    各 repo_id 必须都在这个父目录下存在，且格式是 LeRobot 数据集目录。
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
cd "$EVO_RL_ROOT"

DATASET_PARENT="$(dirname "$DATASET_ROOT")"
SOURCE_REPO_IDS="${MERGE_SOURCE_REPO_IDS:-$HF_REPO ${ROLLOUT_HF_REPO:-fmc3/pickup_round2}}"
MERGED_REPO_ID="${MERGE_REPO_ID:-fmc3/pickup_merged}"
MERGED_ROOT="${MERGE_ROOT:-$DATASET_PARENT}"

# 把空格分隔的 repo_id 列表转成 Python list 字符串
REPO_IDS_PY="[$(echo "$SOURCE_REPO_IDS" | tr ' ' '\n' | sed "s/.*/'&'/" | paste -sd ',')]"

echo ">>> 合并数据集"
echo "    sources: $SOURCE_REPO_IDS"
echo "    output:  $MERGED_REPO_ID  (root: $MERGED_ROOT)"

if [ -d "$MERGED_ROOT/$MERGED_REPO_ID" ]; then
  echo "!!! 合并目标已存在: $MERGED_ROOT/$MERGED_REPO_ID"
  echo "    换 MERGE_REPO_ID 或手动删除旧目录后重跑。"
  exit 1
fi

"$PYTHON_BIN" -m lerobot.scripts.lerobot_edit_dataset \
  --repo_id="$MERGED_REPO_ID" \
  --root="$MERGED_ROOT" \
  --operation.type=merge \
  --operation.repo_ids="$REPO_IDS_PY" \
  --push_to_hub=false

echo ">>> 合并完成: $MERGED_ROOT/$MERGED_REPO_ID"
echo "    下一步: 在 env.sh 把 HF_REPO/DATASET_ROOT 改成合并后的数据集，提高 VALUE_INFER_TAG，重跑第 5~7 步。"
