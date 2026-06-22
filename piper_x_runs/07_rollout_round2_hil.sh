#!/usr/bin/env bash
# 第 7 步:部署 rollout —— 挂训练好的 ACP 策略采下一轮(round2),人随时介入纠错。
# 先在 env.sh 的「★第 7 步★」段确认 POLICY_PATH / ROLLOUT_* / ACP_INFER_* 。
# 录制热键:i 干预切换 | s 成功结束 | f 失败结束 | → 提前结束 | ← 重录本条 | Esc 停止
#   被 i 接管的帧 → 第 3 步会被 force_intervention_positive 强制标成正例。
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

# --- 前置检查:策略 checkpoint 必须已存在(训练到 >=5000 步才会有 last/) ---
if [ ! -d "$POLICY_PATH" ]; then
  echo "!!! 策略目录不存在: $POLICY_PATH"
  echo "    训练每 5000 步才存一次 checkpoint。先看进度:"
  echo "    ls $EVO_RL_ROOT/outputs/train/piperx_acp_round1/checkpoints/"
  echo "    或把 POLICY_PATH 指到某个具体步数,例:.../checkpoints/020000/pretrained_model"
  exit 1
fi

# --- round2 目录不能和 round1 撞;已有真实数据时默认保护退出,续录设 ROLLOUT_RESUME=true ---
INFO_JSON="$ROLLOUT_DATASET_ROOT/meta/info.json"
if [ "${ROLLOUT_RESUME:-false}" = "true" ]; then
  if [ ! -f "$INFO_JSON" ]; then
    echo "!!! ROLLOUT_RESUME=true 但本地数据集不存在或不完整: $ROLLOUT_DATASET_ROOT"
    echo "    缺少: $INFO_JSON"
    echo "    续录必须指向已有本地 LeRobot 数据集;要新录请设 ROLLOUT_RESUME=false 并换新目录或清掉空目录。"
    echo "    查本机已有数据集: find /home/phl/workspace/dataset/Robot/piperx -maxdepth 3 -path '*/meta/info.json' -print"
    exit 1
  fi
  EP=$("$PYTHON_BIN" -c "import json,sys; print(json.load(open('$INFO_JSON')).get('total_episodes', -1))" 2>/dev/null || echo "-1")
  if [ "$EP" = "0" ] || [ "$EP" = "-1" ]; then
    echo "!!! ROLLOUT_RESUME=true 但目标数据集没有可续录的真实 episode: $ROLLOUT_DATASET_ROOT (total_episodes=$EP)"
    echo "    要新录请设 ROLLOUT_RESUME=false;要续录请把 ROLLOUT_DATASET_ROOT 指到已有 episode 的数据集。"
    exit 1
  fi
  echo ">>> 续录已有 round2 数据集: $ROLLOUT_DATASET_ROOT (当前 $EP 条,本次追加 $ROLLOUT_NUM_EPISODES 条)"
elif [ -e "$ROLLOUT_DATASET_ROOT" ]; then
  if [ ! -f "$INFO_JSON" ]; then
    if [ -d "$ROLLOUT_DATASET_ROOT" ] && [ -z "$(find "$ROLLOUT_DATASET_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
      echo ">>> 检测到空目录(上次启动失败留下),自动清理: $ROLLOUT_DATASET_ROOT"
      rm -rf "$ROLLOUT_DATASET_ROOT"
    else
      echo "!!! round2 目录已存在但不是完整 LeRobot 数据集: $ROLLOUT_DATASET_ROOT"
      echo "    缺少: $INFO_JSON"
      echo "    不会自动删(怕误删数据)。请手动检查/挪走,或换 ROLLOUT_DATASET_ROOT。"
      exit 1
    fi
  else
    # 失败的启动(如连不上臂)会在 robot.connect 前就建出 0 episode 的空骨架。
    # 空骨架自动删掉(方便重试);有真实 episode 才拦下,绝不删数据。
    EP=$("$PYTHON_BIN" -c "import json,sys; print(json.load(open('$INFO_JSON')).get('total_episodes', -1))" 2>/dev/null || echo "-1")
    if [ "$EP" = "0" ]; then
      echo ">>> 检测到空骨架目录(0 episode,上次启动失败留下),自动清理: $ROLLOUT_DATASET_ROOT"
      rm -rf "$ROLLOUT_DATASET_ROOT"
    else
      echo "!!! round2 目录已存在且含 $EP 条 episode: $ROLLOUT_DATASET_ROOT"
      echo "    不会自动删(怕误删数据)。要续录加 ROLLOUT_RESUME=true;要重来请手动挪走或换 ROLLOUT_DATASET_ROOT。"
      exit 1
    fi
  fi
fi

CAM_ARGS=()
if [ "${USE_CAMERAS:-0}" = "1" ]; then
  CAM_ARGS=( --robot.cameras="$ROBOT_CAMERAS" )
  echo ">>> 已启用相机: $ROBOT_CAMERAS"
else
  echo "!!! 挂策略 rollout 必须带相机(smolvla 吃 observation.images.*)。请在 env.sh 设 USE_CAMERAS=1。"
  exit 1
fi

if [ "${POLICY_SYNC_TO_TELEOP:-true}" != "true" ]; then
  echo "!!! PiPER-X HIL 要求主臂/从臂都在 0xFC follower 输出模式并 1:1 同步; 强制 POLICY_SYNC_TO_TELEOP=true。"
  POLICY_SYNC_TO_TELEOP=true
fi

if [ "${LEADER_INTERVENTION_MANUAL_CONTROL:-true}" = "true" ] && [ "${LEADER_MANUAL_CONTROL_MODE:-linked_teaching}" = "teaching" ]; then
  echo "!!! 不支持在 HIL 中实时切到 teaching/0xFA。"
  echo "    PiPER master/teaching 模式不能稳定接收外部控制,且常需要断电重上电才切回 0xFC。"
  echo "    请使用默认 linked_teaching,或设 LEADER_INTERVENTION_MANUAL_CONTROL=false 只读主臂动作。"
  exit 1
fi

GRAV_ARGS=()
if [ "${LEADER_MANUAL_CONTROL_MODE:-linked_teaching}" = "gravity_comp" ]; then
  if [ -n "${HIL_GRAV_TX_RATIO:-}" ]; then
    GRAV_ARGS+=( --teleop.gravity_comp_tx_ratio="[$HIL_GRAV_TX_RATIO,$HIL_GRAV_TX_RATIO,$HIL_GRAV_TX_RATIO,$HIL_GRAV_TX_RATIO,$HIL_GRAV_TX_RATIO,$HIL_GRAV_TX_RATIO]" )
  elif [ -n "${GRAV_TX_RATIO:-}" ]; then
    GRAV_ARGS+=( --teleop.gravity_comp_tx_ratio="[$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO,$GRAV_TX_RATIO]" )
  fi
  [ -n "${HIL_GRAV_TORQUE_LIMIT:-}" ] && GRAV_ARGS+=( --teleop.gravity_comp_torque_limit="$HIL_GRAV_TORQUE_LIMIT" )
  [ -z "${HIL_GRAV_TORQUE_LIMIT:-}" ] && [ -n "${GRAV_TORQUE_LIMIT:-}" ] && GRAV_ARGS+=( --teleop.gravity_comp_torque_limit="$GRAV_TORQUE_LIMIT" )
  [ -n "${HIL_GRAV_RAMP_S:-}" ] && GRAV_ARGS+=( --teleop.gravity_comp_ramp_s="$HIL_GRAV_RAMP_S" )
  [ -n "${GRAV_BASE_RPY:-}" ] && GRAV_ARGS+=( --teleop.gravity_comp_base_rpy_deg="[$GRAV_BASE_RPY]" )
fi

echo ">>> 策略:      $POLICY_PATH"
echo ">>> 相机改名:  $ROLLOUT_RENAME_MAP"
echo ">>> ACP 推理:  enable=$ACP_INFER_ENABLE use_cfg=$ACP_INFER_USE_CFG cfg_beta=$ACP_INFER_CFG_BETA"
echo ">>> 主从同步:  policy_sync_to_teleop=$POLICY_SYNC_TO_TELEOP  leader_manual_control=${LEADER_MANUAL_CONTROL:-false}  command_high_follow=${LEADER_COMMAND_HIGH_FOLLOW:-true}(true=策略阶段主臂高速跟随)"
echo ">>> 人工接管:  intervention_manual_control=${LEADER_INTERVENTION_MANUAL_CONTROL:-true}  manual_control_mode=${LEADER_MANUAL_CONTROL_MODE:-linked_teaching}"
if [ "${LEADER_INTERVENTION_MANUAL_CONTROL:-true}" = "true" ] && [ "${LEADER_MANUAL_CONTROL_MODE:-linked_teaching}" = "gravity_comp" ]; then
  echo ">>> 接管重补:  ${GRAV_ARGS[*]:-默认}"
elif [ "${LEADER_INTERVENTION_MANUAL_CONTROL:-true}" = "true" ] && [ "${LEADER_MANUAL_CONTROL_MODE:-linked_teaching}" = "linked_teaching" ]; then
  echo ">>> 接管模式:  linked_teaching (后臂保持 0xFC;按后臂物理示教按钮后读取 GetArmJointMsgs 转发)"
else
  echo ">>> 接管模式:  teleop-like (主臂保持 0xFC, 只读取动作)"
fi
echo ">>> 回 reset:   failure_reset_duration_s=${HIL_RESET_DURATION_S:-10}"
echo ">>> 采到:      $ROLLOUT_HF_REPO  ($ROLLOUT_DATASET_ROOT)  条数=$ROLLOUT_NUM_EPISODES  resume=${ROLLOUT_RESUME:-false}"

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
  --teleop.manual_control="${LEADER_MANUAL_CONTROL:-false}" \
  --teleop.command_high_follow="${LEADER_COMMAND_HIGH_FOLLOW:-true}" \
  --teleop.manual_control_mode="${LEADER_MANUAL_CONTROL_MODE:-linked_teaching}" \
  --teleop.enable_timeout_s="${LEADER_ENABLE_TIMEOUT_S:-10}" \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60 \
  "${GRAV_ARGS[@]}" \
  --policy.path="$POLICY_PATH" \
  --policy.device="$POLICY_DEVICE" \
  --policy_sync_to_teleop="$POLICY_SYNC_TO_TELEOP" \
  --intervention_manual_control="${LEADER_INTERVENTION_MANUAL_CONTROL:-true}" \
  --failure_reset_duration_s="${HIL_RESET_DURATION_S:-10}" \
  --dataset.rename_map="$ROLLOUT_RENAME_MAP" \
  --acp_inference.enable="$ACP_INFER_ENABLE" \
  --acp_inference.use_cfg="$ACP_INFER_USE_CFG" \
  --acp_inference.cfg_beta="$ACP_INFER_CFG_BETA" \
  --dataset.repo_id="$ROLLOUT_HF_REPO" \
  --dataset.root="$ROLLOUT_DATASET_ROOT" \
  --resume="${ROLLOUT_RESUME:-false}" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$ROLLOUT_NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME_S" \
  --dataset.reset_time_s="$RESET_TIME_S" \
  --dataset.fps=30 \
  --dataset.video="$DATASET_VIDEO" \
  --dataset.push_to_hub="$PUSH_TO_HUB" \
  --display_data="$DISPLAY_DATA" \
  --display_compressed_images="$DISPLAY_COMPRESSED_IMAGES"

echo ">>> rollout 结束。质检: lerobot-dataset-report --dataset $ROLLOUT_HF_REPO --root $ROLLOUT_DATASET_ROOT"
echo ">>> 下一步:合并 round1+round2 → TAG 提到 round2 重跑 value-train/infer/ACP-train(见文档第 5 步)。"
