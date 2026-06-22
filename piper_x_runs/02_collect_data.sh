#!/usr/bin/env bash
# 第 2 步:人在回路采集数据。先编辑 env.sh 里 ★必改★ 段(HF_REPO / TASK 等)。
# 录制热键:i 干预切换 | s 成功结束 | f 失败结束 | → 提前结束 | ← 重录本条 | Esc 停止
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

CAM_ARGS=()
if [ "${USE_CAMERAS:-0}" = "1" ]; then
  CAM_ARGS=( --robot.cameras="$ROBOT_CAMERAS" )
  echo ">>> 已启用相机: $ROBOT_CAMERAS"
else
  echo ">>> 未启用相机(USE_CAMERAS=0)。VLA 训练通常需要相机,确认这是你要的。"
fi

# 重力补偿调参:默认不覆盖 piperx_leader 的 Evo-RL 默认值;显式 GRAV_*/HIL_GRAV_* 才生效。
GRAV_ARGS=()
GRAV_TX="${GRAV_TX_RATIO:-${HIL_GRAV_TX_RATIO:-}}"
GRAV_LIMIT="${GRAV_TORQUE_LIMIT:-${HIL_GRAV_TORQUE_LIMIT:-}}"
GRAV_RAMP="${GRAV_RAMP_S:-${HIL_GRAV_RAMP_S:-}}"
[ -n "${GRAV_TX:-}" ]           && GRAV_ARGS+=( --teleop.gravity_comp_tx_ratio="[$GRAV_TX,$GRAV_TX,$GRAV_TX,$GRAV_TX,$GRAV_TX,$GRAV_TX]" )
[ -n "${GRAV_LIMIT:-}" ]        && GRAV_ARGS+=( --teleop.gravity_comp_torque_limit="$GRAV_LIMIT" )
[ -n "${GRAV_RAMP:-}" ]         && GRAV_ARGS+=( --teleop.gravity_comp_ramp_s="$GRAV_RAMP" )
[ -n "${GRAV_BASE_RPY:-}" ]     && GRAV_ARGS+=( --teleop.gravity_comp_base_rpy_deg="[$GRAV_BASE_RPY]" )
[ ${#GRAV_ARGS[@]} -gt 0 ] && echo ">>> 重力补偿覆盖: ${GRAV_ARGS[*]}"

echo ">>> 采集到数据集: $HF_REPO  | 任务: $TASK  | 条数: $NUM_EPISODES  | push_to_hub=$PUSH_TO_HUB"
ROOT_ARGS=()
[ -n "${DATASET_ROOT:-}" ] && ROOT_ARGS=( --dataset.root="$DATASET_ROOT" )

"$PYTHON_BIN" -m lerobot.scripts.lerobot_human_inloop_record \
  --robot.type=piperx_follower \
  --robot.port="$FOLLOWER_CAN" \
  --robot.id="$FOLLOWER_ID" \
  --robot.require_calibration=false \
  --robot.speed_ratio="${SPEED_RATIO:-100}" \
  "${CAM_ARGS[@]}" \
  --teleop.type=piperx_leader \
  --teleop.port="$LEADER_CAN" \
  --teleop.id="$LEADER_ID" \
  --teleop.require_calibration=false \
  --teleop.manual_control=true \
  --teleop.manual_control_mode="${LEADER_MANUAL_CONTROL_MODE:-gravity_comp}" \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60 \
  "${GRAV_ARGS[@]}" \
  --dataset.repo_id="$HF_REPO" \
  "${ROOT_ARGS[@]}" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME_S" \
  --dataset.reset_time_s="$RESET_TIME_S" \
  --dataset.fps=30 \
  --dataset.video="$DATASET_VIDEO" \
  --dataset.push_to_hub="$PUSH_TO_HUB" \
  --display_data="$DISPLAY_DATA" \
  --display_compressed_images="$DISPLAY_COMPRESSED_IMAGES"

echo ">>> 采集结束。质检: lerobot-dataset-report --dataset $HF_REPO${DATASET_ROOT:+ --root $DATASET_ROOT}"
