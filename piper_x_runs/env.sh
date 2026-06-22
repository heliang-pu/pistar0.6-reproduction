#!/usr/bin/env bash
# ============================================================================
# PiPER-X 单臂主从遥操 / 采集 —— 公共配置(被其他脚本 source)
# 由 Claude 生成。可随意修改、移动或删除整个 piper_x_runs/ 目录。
# ============================================================================

# --- 激活 evo-rl 环境 ---
source /home/phl/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl

# --- 当前仓库路径 / Python 入口 ---
_PIPER_X_RUNS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_DEFAULT_EVO_RL_ROOT="$(cd "$_PIPER_X_RUNS_DIR/.." && pwd)"
export EVO_RL_ROOT="${EVO_RL_ROOT:-$_DEFAULT_EVO_RL_ROOT}"
export PYTHON_BIN="${PYTHON_BIN:-/home/phl/miniconda3/envs/evo-rl/bin/python}"
export PATH="/home/phl/miniconda3/envs/evo-rl/bin:$PATH"
export PYTHONPATH="$EVO_RL_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# --- CAN 口(已做到插上自动激活,通常无需改)---
export FOLLOWER_CAN=can_follower   # 从臂(执行动作)
export LEADER_CAN=can_leader       # 主臂(手扶示教)

# --- 机器人/遥操 id(随意命名;require_calibration=false 时仅作标识)---
export FOLLOWER_ID=my_piperx_follower
export LEADER_ID=my_piperx_leader

# --- 从臂限速(0-100;首次试小一点更安全,确认稳了再调大)---
export SPEED_RATIO="${SPEED_RATIO:-20}"

# ============================== ★ 常改 ★ ==============================
# --- 数据集(默认是你当前已经采到 201 条的 round1_300)---
export HF_REPO="${HF_REPO:-fmc3/pickup_round1_300}"
export TASK="${TASK:-Pull the red phone out from the right side of the tray and insert it into the left side}"
export DATASET_ROOT="${DATASET_ROOT:-/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300}"
export NUM_EPISODES="${NUM_EPISODES:-200}"
export EPISODE_TIME_S="${EPISODE_TIME_S:-60}"       # 每条最长录制秒数(到点自动结束;也可中途按 s/f 提前结束)
export RESET_TIME_S="${RESET_TIME_S:-5}"
export PUSH_TO_HUB="${PUSH_TO_HUB:-false}"          # 先 false 本地存;确认无误再改 true 上传
export DATASET_VIDEO="${DATASET_VIDEO:-true}"
export DISPLAY_DATA="${DISPLAY_DATA:-true}"
export DISPLAY_COMPRESSED_IMAGES="${DISPLAY_COMPRESSED_IMAGES:-true}"
# =====================================================================

# --- 相机(已填你机器上的双 RealSense:top + left_wrist)---
export USE_CAMERAS="${USE_CAMERAS:-1}"              # 1=带相机(VLA 训练需要);0=纯关节
DEFAULT_ROBOT_CAMERAS='{ top: {type: intelrealsense, serial_number_or_name: "420222072816", width: 640, height: 480, fps: 30, warmup_s: 8}, left_wrist: {type: intelrealsense, serial_number_or_name: "347522071712", width: 640, height: 480, fps: 30, warmup_s: 8}}'
export ROBOT_CAMERAS="${ROBOT_CAMERAS:-$DEFAULT_ROBOT_CAMERAS}"

# --- Pi*0.6 value 训练 ---
export VALUE_VISION_REPO_ID="/home/phl/workspace/model/google/siglip-so400m-patch14-384"
export VALUE_LANGUAGE_REPO_ID="/home/phl/workspace/model/google/gemma-3-270m"
export VALUE_DTYPE=bfloat16
export VALUE_DEVICE=cuda
export VALUE_BATCH_SIZE=26                          # 本机实测最大稳定点:batch=27/28 OOM,26约47.8GB
export VALUE_NUM_WORKERS=4
export VALUE_SEED=1000
export VALUE_FREEZE_VISION_ENCODER=false            # 项目默认:不冻结
export VALUE_FREEZE_LANGUAGE_MODEL=false            # 项目默认:不冻结
export VALUE_USE_GRADIENT_CHECKPOINTING=false       # 49GB显存实测可关闭,速度更好且吃满显存
export VALUE_BENCH_STEPS=200
export VALUE_BENCH_SAVE_FREQ=200
export VALUE_BENCH_LOG_FREQ=20
export VALUE_STEPS=8000
export VALUE_SAVE_FREQ=4000
export VALUE_LOG_FREQ=20
export VALUE_BENCH_OUTPUT_DIR="outputs/value_train/pickup_round1_300_pistar06_bench_full"
export VALUE_OUTPUT_DIR="outputs/value_train/pickup_round1_300_pistar06_full"

# --- replay(第 4 步)---
export REPLAY_EPISODE="${REPLAY_EPISODE:-0}"        # 回放哪条 episode(默认 0)

# --- 价值推理回写(第 6 步)---
export VALUE_INFER_TAG="${VALUE_INFER_TAG:-round1}"                  # 列名后缀,和训练轮次一致
export VALUE_INFER_CHECKPOINT_PATH="${VALUE_INFER_CHECKPOINT_PATH:-}" # 留空=自动用 VALUE_OUTPUT_DIR/checkpoints
export VALUE_INFER_BATCH_SIZE="${VALUE_INFER_BATCH_SIZE:-64}"
export VALUE_INFER_N_STEP="${VALUE_INFER_N_STEP:-50}"
export VALUE_INFER_POSITIVE_RATIO="${VALUE_INFER_POSITIVE_RATIO:-0.3}"

# --- ACP 策略训练(第 7 步)---
# indicator_field 自动从 VALUE_INFER_TAG 构造: complementary_info.acp_indicator_<TAG>
export POLICY_TYPE="${POLICY_TYPE:-smolvla}"
export POLICY_PRETRAINED_PATH="${POLICY_PRETRAINED_PATH:-lerobot/smolvla_base}"
export POLICY_TRAIN_STEPS="${POLICY_TRAIN_STEPS:-20000}"
export POLICY_TRAIN_BATCH_SIZE="${POLICY_TRAIN_BATCH_SIZE:-8}"
export POLICY_TRAIN_SAVE_FREQ="${POLICY_TRAIN_SAVE_FREQ:-5000}"
export POLICY_TRAIN_LOG_FREQ="${POLICY_TRAIN_LOG_FREQ:-200}"
export POLICY_TRAIN_DROPOUT_PROB="${POLICY_TRAIN_DROPOUT_PROB:-0.1}"
export POLICY_TRAIN_OUTPUT_DIR="${POLICY_TRAIN_OUTPUT_DIR:-outputs/train/piperx_acp_${VALUE_INFER_TAG:-round1}}"

# --- 数据集合并(第 9 步)---
# MERGE_SOURCE_REPO_IDS: 空格分隔的源 repo_id 列表,例: "fmc3/pickup_round1_300 fmc3/pickup_round2"
export MERGE_SOURCE_REPO_IDS="${MERGE_SOURCE_REPO_IDS:-}"
export MERGE_REPO_ID="${MERGE_REPO_ID:-fmc3/pickup_merged}"
export MERGE_ROOT="${MERGE_ROOT:-}"   # 留空=自动用 DATASET_ROOT 的父目录

# --- 主臂重力补偿调参(★主臂手松后往下掉/扶不住时调这里★)---
# URDF 是"无夹爪"版,比真臂轻 → 多半需要 tx_ratio>1。留空=用默认。
# 调法:先升 TX_RATIO(1.0→1.15→1.3…),手感发飘/上漂就回调;
#       伸直时肩部塌 → 升 TORQUE_LIMIT(8→12→15)。一次只调一个,小步来。
export GRAV_TX_RATIO=""        # 单个数,会展开成 6 关节同值,例:1.15
export GRAV_TORQUE_LIMIT=""    # 例:12   (默认 8)
export GRAV_BASE_RPY=""        # 仅当基座非竖直安装时设 "roll,pitch,yaw"(度),例:0,0,0

# ====================== ★ 第 7 步:rollout(挂策略+人工介入)★ ======================
# 用训练好的 ACP 策略再采一轮(round2),人随时按 i 接管纠错。被 07_rollout_round2_hil.sh 使用。
# 策略 checkpoint:训练每 5000 步存一次,last 软链指向最新;训练没到 5000 步前这里还不存在。
export POLICY_PATH="${POLICY_PATH:-$EVO_RL_ROOT/outputs/train/piperx_acp_round1/checkpoints/last/pretrained_model}"
export POLICY_DEVICE="${POLICY_DEVICE:-cuda}"

# round2 数据集(★必须和 round1 不同目录★,否则 lerobot 拒绝覆盖)
export ROLLOUT_HF_REPO="${ROLLOUT_HF_REPO:-fmc3/pickup_round2}"
export ROLLOUT_DATASET_ROOT="${ROLLOUT_DATASET_ROOT:-/home/phl/workspace/dataset/Robot/piperx/pickup_round2}"
export ROLLOUT_NUM_EPISODES="${ROLLOUT_NUM_EPISODES:-20}"
# true=在已有 round2 数据集后继续追加采集 ROLLOUT_NUM_EPISODES 条;false=已有真实 episode 时保护退出。
export ROLLOUT_RESUME="${ROLLOUT_RESUME:-false}"

# 相机改名:把机器人 top/left_wrist 映射到 smolvla 期望的 camera1/camera2(camera3 留空)。
# 只改"喂给策略"的观测键;round2 仍按 top/left_wrist 存盘,可与 round1 合并。
export ROLLOUT_RENAME_MAP="${ROLLOUT_RENAME_MAP:-{\"observation.images.top\": \"observation.images.camera1\", \"observation.images.left_wrist\": \"observation.images.camera2\"}}"

# ACP 推理条件化:enable=true 时给任务追加 "Advantage: positive",让策略按正优势的好行为执行。
export ACP_INFER_ENABLE="${ACP_INFER_ENABLE:-true}"
export ACP_INFER_USE_CFG="${ACP_INFER_USE_CFG:-false}"   # true=classifier-free guidance(更强条件化,需跑两遍前向)
export ACP_INFER_CFG_BETA="${ACP_INFER_CFG_BETA:-1.0}"   # 仅 use_cfg=true 时生效,>1 放大正条件

# --- 主臂行为 ---
# PiPER/PiPER-X 要求主臂也在 0xFC follower/motion-output 模式,和从臂 1:1 接同一个输出。
export POLICY_SYNC_TO_TELEOP="${POLICY_SYNC_TO_TELEOP:-true}"
# 开局到起始位、每集保存后回 reset pose 的插值耗时。
export HIL_RESET_DURATION_S="${HIL_RESET_DURATION_S:-10}"
# policy rollout 时保持 false:主臂作为 0xFC 运动输出臂同步策略。
export LEADER_MANUAL_CONTROL="${LEADER_MANUAL_CONTROL:-false}"
# 策略阶段后臂要像从臂一样高速跟随 policy,否则主臂会锁住不动。
# 接管时仍用 linked_teaching + 物理示教按钮;不要在策略阶段打开示教绿灯。
export LEADER_COMMAND_HIGH_FOLLOW="${LEADER_COMMAND_HIGH_FOLLOW:-true}"
# 按 i 人工接管时默认走松灵推荐的"联动示教模式从臂接管":后臂保持 0xFC 从臂身份,
# 人按后臂物理示教按钮进入底层自带重补,软件读 GetArmJointMsgs() 转发给前臂。
export LEADER_INTERVENTION_MANUAL_CONTROL="${LEADER_INTERVENTION_MANUAL_CONTROL:-true}"
# 仅当 LEADER_INTERVENTION_MANUAL_CONTROL=true 时生效:
# linked_teaching=从臂身份+物理示教按钮(推荐);gravity_comp=本地 MIT 重补;teaching=切 0xFA(不适合 HIL 实时切换)。
export LEADER_MANUAL_CONTROL_MODE="${LEADER_MANUAL_CONTROL_MODE:-linked_teaching}"
# HIL MIT 重力补偿参数。仅 LEADER_MANUAL_CONTROL_MODE=gravity_comp 时生效。
# 上游 piperx_leader 是 1.0/8.0,但你这套 HIL 直接 1.0 且无 ramp 会激振。
# 现场默认用中间档;仍下沉再小步提高 HIL_GRAV_TX_RATIO(0.60→0.75→0.90),发飘/前后晃就回调。
export HIL_GRAV_TX_RATIO="${HIL_GRAV_TX_RATIO:-0.60}"
export HIL_GRAV_TORQUE_LIMIT="${HIL_GRAV_TORQUE_LIMIT:-8.0}"
export HIL_GRAV_RAMP_S="${HIL_GRAV_RAMP_S:-0.3}"
export LEADER_ENABLE_TIMEOUT_S="${LEADER_ENABLE_TIMEOUT_S:-10}"   # 使能等待秒数(默认3太短,放宽到10)
# ==============================================================================
