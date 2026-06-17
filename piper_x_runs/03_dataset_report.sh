#!/usr/bin/env bash
# 检查当前 env.sh 指向的数据集: episode 数、成功率、视频/状态 schema。
set -euo pipefail

cd "$(dirname "$0")"
source ./env.sh
cd "$EVO_RL_ROOT"

echo ">>> Dataset report"
echo "    repo_id: $HF_REPO"
echo "    root:    $DATASET_ROOT"

"$PYTHON_BIN" -m lerobot.scripts.lerobot_dataset_report \
  --dataset "$DATASET_ROOT"
