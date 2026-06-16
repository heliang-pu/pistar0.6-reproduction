#!/usr/bin/env bash
# ============================================================================
# PiPER-X 单臂主从遥操 / 采集 —— 公共配置(被其他脚本 source)
# 由 Claude 生成。可随意修改、移动或删除整个 piper_x_runs/ 目录。
# ============================================================================

# --- 激活 evo-rl 环境 ---
source /home/phl/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl

# --- CAN 口(已在本机确认存在且 UP,通常无需改)---
export FOLLOWER_CAN=can_follower   # 从臂(执行动作)
export LEADER_CAN=can_leader       # 主臂(手扶示教)

# --- 机器人/遥操 id(随意命名;require_calibration=false 时仅作标识)---
export FOLLOWER_ID=my_piperx_follower
export LEADER_ID=my_piperx_leader

# ============================== ★ 必改 ★ ==============================
# --- 数据集 ---
export HF_REPO="your-hf-name/piperx_task1"      # ← 改成 你的HF用户名/数据集名
export TASK="pick up the object and place it"    # ← 改成你的任务描述(英文,会写进 task text)
export NUM_EPISODES=20
export EPISODE_TIME_S=30
export RESET_TIME_S=15
export PUSH_TO_HUB=false                          # 先 false 本地存;确认无误再改 true 上传
# =====================================================================

# --- 相机(可选,但 VLA 训练几乎必需)---
# 先用 `lerobot-find-cameras` 找出 /dev/v4l/by-path/... 路径再填。
export USE_CAMERAS=0                               # 设 1 才会带上相机参数
export ROBOT_CAMERAS='{ front: {type: opencv, index_or_path: "/dev/v4l/by-path/CHANGE_ME", width: 640, height: 480, fps: 30, fourcc: "MJPG"}}'

# --- 主臂重力补偿调参(★主臂手松后往下掉/扶不住时调这里★)---
# URDF 是"无夹爪"版,比真臂轻 → 多半需要 tx_ratio>1。留空=用默认。
# 调法:先升 TX_RATIO(1.0→1.15→1.3…),手感发飘/上漂就回调;
#       伸直时肩部塌 → 升 TORQUE_LIMIT(8→12→15)。一次只调一个,小步来。
export GRAV_TX_RATIO=""        # 单个数,会展开成 6 关节同值,例:1.15
export GRAV_TORQUE_LIMIT=""    # 例:12   (默认 8)
export GRAV_BASE_RPY=""        # 仅当基座非竖直安装时设 "roll,pitch,yaw"(度),例:0,0,0
