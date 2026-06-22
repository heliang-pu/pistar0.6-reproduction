#!/usr/bin/env bash
# 第 4 步(可选):在机器臂上回放采集好的某条 episode,目测动作质量。
# 用法:REPLAY_EPISODE=3 bash 04_replay.sh
# 默认回放 episode 0。Ctrl-C 退出。
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
cd "$EVO_RL_ROOT"

EPISODE="${REPLAY_EPISODE:-0}"

echo ">>> 回放 $HF_REPO  episode=$EPISODE"
echo "    root: $DATASET_ROOT"
echo "    按 Ctrl-C 退出。"

"$PYTHON_BIN" -m lerobot.scripts.lerobot_replay \
  --robot.type=piperx_follower \
  --robot.port="$FOLLOWER_CAN" \
  --robot.id="$FOLLOWER_ID" \
  --robot.require_calibration=false \
  --robot.speed_ratio="${SPEED_RATIO:-20}" \
  --dataset.repo_id="$HF_REPO" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.episode="$EPISODE" \
  --dataset.fps=30
