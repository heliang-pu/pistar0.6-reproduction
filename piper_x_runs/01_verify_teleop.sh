#!/usr/bin/env bash
# 第 1 步:验证主从遥操(不录数据)。手扶 LEADER 主臂,FOLLOWER 从臂应实时跟随。
# 退出按 Ctrl-C。确认联动正常后再跑 02_collect_data.sh。
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

# 重力补偿可选调参(在 env.sh 设 GRAV_* 后生效)
GRAV_ARGS=()
[ -n "${GRAV_TX_RATIO:-}" ]     && GRAV_ARGS+=( --teleop.gravity_comp_tx_ratio="[$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO]" )
[ -n "${GRAV_TORQUE_LIMIT:-}" ] && GRAV_ARGS+=( --teleop.gravity_comp_torque_limit="$GRAV_TORQUE_LIMIT" )
[ -n "${GRAV_BASE_RPY:-}" ]     && GRAV_ARGS+=( --teleop.gravity_comp_base_rpy_deg="[$GRAV_BASE_RPY]" )
[ ${#GRAV_ARGS[@]} -gt 0 ] && echo ">>> 重力补偿覆盖: ${GRAV_ARGS[*]}"

echo ">>> 手扶 [$LEADER_CAN] 主臂,观察 [$FOLLOWER_CAN] 从臂是否跟随。Ctrl-C 退出。"
"$PYTHON_BIN" -m lerobot.scripts.lerobot_teleoperate \
  --robot.type=piperx_follower \
  --robot.port="$FOLLOWER_CAN" \
  --robot.id="$FOLLOWER_ID" \
  --robot.require_calibration=false \
  --robot.speed_ratio="${SPEED_RATIO:-100}" \
  --teleop.type=piperx_leader \
  --teleop.port="$LEADER_CAN" \
  --teleop.id="$LEADER_ID" \
  --teleop.require_calibration=false \
  --teleop.manual_control=false \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60 \
  "${GRAV_ARGS[@]}"
