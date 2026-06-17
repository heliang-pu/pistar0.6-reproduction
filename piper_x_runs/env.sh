#!/usr/bin/env bash
# ============================================================================
# PiPER-X 单臂主从遥操 / 采集 —— 公共配置(被其他脚本 source)
# 由 Claude 生成。可随意修改、移动或删除整个 piper_x_runs/ 目录。
# ============================================================================

# --- 激活 evo-rl 环境 ---
source /home/phl/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl

# --- Evo-RL 路径 / Python 入口 ---
export EVO_RL_ROOT="${EVO_RL_ROOT:-/home/phl/workspace/Evo-RL}"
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
export SPEED_RATIO=20

# ============================== ★ 常改 ★ ==============================
# --- 数据集(默认是你当前已经采到 201 条的 round1_300)---
export HF_REPO="fmc3/pickup_round1_300"
export TASK="Pull the red phone out from the right side of the tray and insert it into the left side"
export DATASET_ROOT="/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300"
export NUM_EPISODES=200
export EPISODE_TIME_S=30
export RESET_TIME_S=5
export PUSH_TO_HUB=false                            # 先 false 本地存;确认无误再改 true 上传
export DATASET_VIDEO=true
export DISPLAY_DATA=true
export DISPLAY_COMPRESSED_IMAGES=true
# =====================================================================

# --- 相机(已填你机器上的双 RealSense:top + left_wrist)---
export USE_CAMERAS=1                                # 1=带相机(VLA 训练需要);0=纯关节
export ROBOT_CAMERAS='{ top: {type: intelrealsense, serial_number_or_name: "420222072816", width: 640, height: 480, fps: 30, warmup_s: 8}, left_wrist: {type: intelrealsense, serial_number_or_name: "347522071712", width: 640, height: 480, fps: 30, warmup_s: 8}}'

# --- Pi*0.6 value 训练 ---
export VALUE_VISION_REPO_ID="/home/phl/workspace/model/google/siglip-so400m-patch14-384"
export VALUE_LANGUAGE_REPO_ID="/home/phl/workspace/model/google/gemma-3-270m"
export VALUE_DTYPE=bfloat16
export VALUE_DEVICE=cuda
export VALUE_BATCH_SIZE=8                           # 全量微调更吃显存;大显存机器可调 32/64
export VALUE_NUM_WORKERS=4
export VALUE_SEED=1000
export VALUE_FREEZE_VISION_ENCODER=false            # 项目默认:不冻结
export VALUE_FREEZE_LANGUAGE_MODEL=false            # 项目默认:不冻结
export VALUE_USE_GRADIENT_CHECKPOINTING=true        # 不冻结时建议打开,降低显存占用
export VALUE_BENCH_STEPS=200
export VALUE_BENCH_SAVE_FREQ=200
export VALUE_BENCH_LOG_FREQ=20
export VALUE_STEPS=8000
export VALUE_SAVE_FREQ=4000
export VALUE_LOG_FREQ=200
export VALUE_BENCH_OUTPUT_DIR="outputs/value_train/pickup_round1_300_pistar06_bench_full"
export VALUE_OUTPUT_DIR="outputs/value_train/pickup_round1_300_pistar06_full"

# --- 主臂重力补偿调参(★主臂手松后往下掉/扶不住时调这里★)---
# URDF 是"无夹爪"版,比真臂轻 → 多半需要 tx_ratio>1。留空=用默认。
# 调法:先升 TX_RATIO(1.0→1.15→1.3…),手感发飘/上漂就回调;
#       伸直时肩部塌 → 升 TORQUE_LIMIT(8→12→15)。一次只调一个,小步来。
export GRAV_TX_RATIO=""        # 单个数,会展开成 6 关节同值,例:1.15
export GRAV_TORQUE_LIMIT=""    # 例:12   (默认 8)
export GRAV_BASE_RPY=""        # 仅当基座非竖直安装时设 "roll,pitch,yaw"(度),例:0,0,0
