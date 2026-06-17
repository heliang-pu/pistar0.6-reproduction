<h1 align="center">FMC3-RobotLab</h1>

<p align="center">
  <a href="https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6"><img alt="FMC3 repository" src="https://img.shields.io/badge/FMC3-Repository-0ea5e9"/></a>
  <a href="https://github.com/huggingface/lerobot"><img alt="lerobot version" src="https://img.shields.io/badge/LeRobot-0.4.4-f59e0b"/></a>
  <a href="#model--dataset"><img alt="hugging face model coming soon" src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Model&message=Coming%20Soon&color=9ca3af"/></a>
  <a href="#model--dataset"><img alt="hugging face dataset coming soon" src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Dataset&message=Coming%20Soon&color=9ca3af"/></a>
  <a href="./LICENSE"><img alt="license" src="https://img.shields.io/badge/License-Apache--2.0-ef4444"/></a>
</p>

<p align="center"><strong>FMC3 Robotics</strong></p>

<p align="center">📖 其他语言版本：<a href="./README.md">English</a> ｜ 简体中文（当前）</p>

<p align="center"><strong>架构总览</strong></p>

<p align="center">
  <img alt="FMC3-RobotLab Pipeline Overview" src="./website/assets/images/overview.png" width="96%"/>
</p>

## 🎯 FMC3-RobotLab 关注点

- **FMC3 内部机器人学习栈**：维护一套覆盖摇操、数据采集、replay、模仿学习、人类介入采集和真实机器人 RL 的实用代码库。
- **PiperX 优先的硬件流程**：支持 AgileX/松灵 PiPER 与 PiPER-X 的单臂、双臂 CAN 主从臂工作流。
- **保持 LeRobot 兼容**：保留 LeRobot 兼容的命令、数据集、策略和机器人注册名，方便内部实验复用上游工具链。

## 🚀 最新动态

- **[2026-03-07]** 新增对 AgileX（PiPER/PiPER-X）的真实世界 RL 支持。
- **[2026-02-26]** 发布首个 SO101 真实世界 RL 基线及可复现的 CLI 工作流。

## 🧭 目录

| 快速上手                               | 训练流水线                                                                   | 项目信息                                    |
| -------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------- |
| [⚡ 快速开始](#quick-start)            | [4) 价值函数训练](#value-function-training)                                  | [模型与数据集](#model--dataset)             |
| [1) 安装](#installation)               | [5) 价值推理](#value-inference)                                              | [社区渠道](#community-channels)             |
| [2) 硬件配置](#hardware-setup)         | [6) 策略训练](#policy-training)                                              | [合作单位](#affiliations)                   |
| [3) 数据采集](#data-collection)        | [7) 闭环 Rollout 与下一轮](#closed-loop-rollout-and-next-round)              | [引用](#citation) / [许可证](#license)      |

<p align="center"><strong>价值可视化结果</strong></p>

<p align="center"><small><strong>成功案例</strong></small></p>

<p align="center">
  <img alt="Value Overlay Success Episode 0405" src="./website/assets/gifs/value_success.gif" width="96%"/>
</p>

<p align="center"><small><strong>失败案例</strong></small></p>

<p align="center">
  <img alt="Value Overlay Failure Episode 0697" src="./website/assets/gifs/value_failure.gif" width="96%"/>
</p>

<p align="center"><strong>策略 Rollout 可视化结果</strong></p>

<p align="center">
  <img alt="Policy Rollout Result 1" src="./website/assets/gifs/policy_rollout_1.gif" width="48%"/>
  <img alt="Policy Rollout Result 2" src="./website/assets/gifs/policy_rollout_2.gif" width="48%"/>
</p>

<p align="center"><strong>人在回路（Human-in-the-Loop）可视化结果</strong></p>

<p align="center">
  <img alt="Human-in-the-Loop Result 1" src="./website/assets/gifs/hitl_1.gif" width="48%"/>
  <img alt="Human-in-the-Loop Result 2" src="./website/assets/gifs/hitl_2.gif" width="48%"/>
</p>

<a id="quick-start"></a>

## ⚡ 快速开始

**以 LeRobot 为对齐基座：** 我们以 LeRobot 作为本代码库的基座，因为它的推理与数据采集逻辑与真实世界 RL 工作流高度契合。

> 📑 **松灵 PiPER-X 单臂命令手册：** 想要一份可直接复制、且逐条核对过源码的 Pi\*0.6（`pistar06`）+ ACP 全流程命令文档（松灵单臂主从臂），见 [docs/pistar06_piperx_single_arm_pipeline.md](docs/pistar06_piperx_single_arm_pipeline.md)。

<a id="installation"></a>

### 1) 安装

```bash
git clone git@github.com:Fmc3-Robotics-Devs/fmc3-piperx-pistar6.git FMC3-RobotLab
cd FMC3-RobotLab
conda create -y -n fmc3-robotlab python=3.10
conda activate fmc3-robotlab
pip install -e .
```

> 兼容性说明：Python 包名和 CLI 入口会继续保留 `lerobot` / `lerobot-*`。这样可以保持 LeRobot 数据集、策略 checkpoint、机器人注册名和 FMC3 现有运行脚本的兼容性。

关于安装细节与平台相关依赖，请参考官方 [LeRobot 配置指南](https://huggingface.co/docs/lerobot/installation)。

<a id="hardware-setup"></a>

### 2) 硬件配置

#### SO 系列（SO100/SO101）

对于 SO 系列的配置，请详细参考[官方教程](https://wiki.seeedstudio.com/cn/lerobot_so100m/)，并在继续之前完成其中的全部安装与配置步骤。
下面的示例以 **SO101** 作为参考配置。

#### 设备路径推荐

推荐的路径策略：

- **机械臂串口：** 使用 `/dev/serial/by-id/`（重启后保持稳定）。
- **相机：** 优先使用 `/dev/v4l/by-id/`；如果 ID 不唯一，则使用 `/dev/v4l/by-path/`。
- 在下面的示例中：机械臂端口使用 `by-id`，相机路径使用 `by-path`。

你可以通过以下命令查看可用的稳定路径：

```bash
ls -l /dev/serial/by-id/
ls -l /dev/v4l/by-id/
ls -l /dev/v4l/by-path/
```

对于单臂用户，无需做大的改动。配置完成后，运行下面的命令以验证系统已为下一阶段做好准备：

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/<SO101_FOLLOWER_PORT> \
  --robot.id=my_so101_follower \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/<SO101_LEADER_PORT> \
  --teleop.id=my_so101_leader
```

对于双臂用户，我们建议将左侧 leader 臂与左侧 follower 臂上对应 4/5/6 号舵机的机械部件做镜像处理，这通常能带来更自然的双臂操作手感。

在运行双臂命令之前，请确保 `~/.cache/huggingface/lerobot/calibration/` 下存在如下标定文件：

```text
calibration/
├── robots
│   └── so_follower
│       ├── bi_so101_follower_left.json
│       └── bi_so101_follower_right.json
└── teleoperators
    └── so_leader
        ├── bi_so101_leader_left.json
        └── bi_so101_leader_right.json
```

该布局与单臂配置略有不同。

然后运行此命令以验证双臂配置：

```bash
lerobot-teleoperate \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=bi_so101_follower \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=bi_so101_leader
```

#### 相机配置

在数据采集之前，请先验证相机映射。

检查每个相机是否支持你的目标设置（例如 `640x480 @ 30`）：

```bash
v4l2-ctl -d /dev/v4l/by-path/<CAM_PATH> --list-formats-ext
```

单臂相机检查（示例）：

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/<SO101_FOLLOWER_PORT> \
  --robot.id=my_so101_follower \
  --robot.cameras='{ front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT_CAM>", width: 640, height: 480, fps: 30}}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/<SO101_LEADER_PORT> \
  --teleop.id=my_so101_leader \
  --display_data=true
```

双臂相机检查（示例）：

```bash
lerobot-teleoperate \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=my_bi_so101_follower \
  --robot.left_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30}}' \
  --robot.right_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT_CAM_PATH>", width: 640, height: 480, fps: 30}}' \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=my_bi_so101_leader \
  --display_data=true
```

对于双臂相机映射，将 `front` 挂在左臂或右臂的相机配置下都可以。如果你使用更多相机视角，也同样可以将它们放在左臂或右臂的相机配置下。

如有需要，你也可以在初始调试阶段使用临时设备路径（例如 `/dev/ttyACM*` 与 `/dev/video*`）。

<a id="agilex-piper-setup"></a>

#### AgileX（PiPER/PiPER-X）

处于主控/示教（master/teaching）模式的 PiPER 机械臂无法接收外部控制指令，因此所有机械臂都必须配置为 follower/运动输出模式（0xFC），且固件版本需为 1.8.5 或以上。

对于 PiPER 系列机器人，在运行遥操作之前，请确保已拉取 Git LFS 资产：

```bash
git lfs pull --include="src/lerobot/assets/piper_description/**,src/lerobot/assets/piper_x_description/**" --exclude="*"
git lfs checkout src/lerobot/assets/piper_description src/lerobot/assets/piper_x_description
```

对于 PiPER 的配置，PiPER 使用 CAN 接口而非串口。
因此请先运行 `lerobot-setup-can` 以确认 CAN 接口可用：

```bash
lerobot-setup-can --mode=setup --interfaces=<LEFT_FOLLOWER_CAN_PORT>,<LEFT_LEADER_CAN_PORT>,<RIGHT_FOLLOWER_CAN_PORT>,<RIGHT_LEADER_CAN_PORT>
```

对于单臂用户，运行下面的命令以验证系统已就绪：

```bash
lerobot-teleoperate \
  --robot.type=piperx_follower \
  --robot.port=<FOLLOWER_CAN_PORT> \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --teleop.type=piperx_leader \
  --teleop.port=<LEADER_CAN_PORT> \
  --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false
```

对于双臂用户，运行此命令以验证双臂遥操作：

```bash
lerobot-teleoperate \
  --robot.type=bi_piperx_follower \
  --robot.id=my_bi_piperx_follower \
  --robot.left_arm_config.port=<LEFT_FOLLOWER_CAN_PORT> \
  --robot.right_arm_config.port=<RIGHT_FOLLOWER_CAN_PORT> \
  --robot.left_arm_config.require_calibration=false \
  --robot.right_arm_config.require_calibration=false \
  --teleop.type=bi_piperx_leader \
  --teleop.id=my_bi_piperx_leader \
  --teleop.left_arm_config.port=<LEFT_LEADER_CAN_PORT> \
  --teleop.right_arm_config.port=<RIGHT_LEADER_CAN_PORT> \
  --teleop.left_arm_config.require_calibration=false \
  --teleop.right_arm_config.require_calibration=false
```

对于 PiPER（非 X 版本），请将 `bi_piperx_follower`/`bi_piperx_leader` 替换为 `bi_piper_follower`/`bi_piper_leader`。

<a id="data-collection"></a>

### 3) 数据采集

使用 `lerobot-human-inloop-record` 采集 rollout 数据。

#### SO 系列（SO100/SO101）

双臂模板：

```bash
lerobot-human-inloop-record \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=my_bi_so101_follower \
  --robot.left_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}}' \
  --robot.right_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}, front: {type: intelrealsense, serial_number_or_name: "<REALSENSE_SN>", width: 640, height: 480, fps: 30, warmup_s: 2}}' \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=my_bi_so101_leader \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --dataset.single_task="<YOUR_TASK_DESCRIPTION>" \
  --dataset.num_episodes=<NUM_EPISODES> \
  --dataset.episode_time_s=<EPISODE_SECONDS> \
  --dataset.reset_time_s=<RESET_SECONDS> \
  --dataset.push_to_hub=true \
  --display_data=true
```

建议：OpenCV 使用 **`fourcc: "MJPG"`**，RealSense 使用 **`warmup_s`**。本示例中 `front` 使用 RealSense，但你可以用相同结构将其切换为 OpenCV。

#### AgileX（PiPER/PiPER-X）

双臂模板（左/右，PiPER-X 示例）：

```bash
lerobot-human-inloop-record \
  --robot.type=bi_piperx_follower \
  --robot.id=my_bi_piperx_follower \
  --robot.left_arm_config.port=<LEFT_FOLLOWER_CAN_PORT> \
  --robot.right_arm_config.port=<RIGHT_FOLLOWER_CAN_PORT> \
  --robot.left_arm_config.require_calibration=false \
  --robot.right_arm_config.require_calibration=false \
  --teleop.type=bi_piperx_leader \
  --teleop.id=my_bi_piperx_leader \
  --teleop.left_arm_config.port=<LEFT_LEADER_CAN_PORT> \
  --teleop.right_arm_config.port=<RIGHT_LEADER_CAN_PORT> \
  --teleop.left_arm_config.require_calibration=false \
  --teleop.right_arm_config.require_calibration=false \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --dataset.single_task="<YOUR_TASK_DESCRIPTION>" \
  --dataset.num_episodes=<NUM_EPISODES> \
  --dataset.episode_time_s=<EPISODE_SECONDS> \
  --dataset.reset_time_s=<RESET_SECONDS> \
  --dataset.push_to_hub=true \
  --display_data=true
```

快捷键：

- `i`：切换介入模式（策略 <-> 遥操作接管）
- `s`：标记成功并结束当前 episode
- `f`：标记失败并结束当前 episode
- `右方向键`：提前结束当前循环
- `左方向键`：提前结束并重新录制当前 episode
- `Esc`：停止录制会话

快速质量检查：

```bash
lerobot-dataset-report --dataset <HF_USERNAME_OR_ORG>/<DATASET_NAME>
```

它会打印：数据集元信息、总量统计、episode 长度统计/直方图、成功/介入指标、任务列表，以及完整的特征 schema。

<a id="value-function-training"></a>

### 4) 价值函数训练

在当前数据集上训练价值函数。当前默认：[Pi\*0.6](https://www.pi.website/blog/pistar06)（`--value.type=pistar06`）。

单 GPU 模板：

```bash
lerobot-value-train \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --value.type=pistar06 \
  --value.dtype=bfloat16 \
  --value.push_to_hub=true \
  --value.repo_id=<HF_USERNAME_OR_ORG>/<VALUE_MODEL_REPO> \
  --batch_size=64 \
  --output_dir=outputs/value_train/<RUN_NAME> \
  --job_name=<RUN_NAME> \
  --wandb.enable=true
```

多 GPU 模板：

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID_LIST> accelerate launch \
  --multi_gpu \
  --num_processes=<NUM_GPUS> \
  --mixed_precision=bf16 \
  $(which lerobot-value-train) \
  --batch_size=32/<NUM_GPUS> \
  <VALUE_TRAIN_ARGS>
```

要接入不同的价值函数，本仓库中的最小路径为：

- 添加 `src/lerobot/values/<your_value>/configuration_<your_value>.py`，并使用 `@PreTrainedConfig.register_subclass("<your_value>")`。
- 添加 `src/lerobot/values/<your_value>/modeling_<your_value>.py`，包含 `<YourValue>Policy(PreTrainedPolicy)`（为 `lerobot-value-train` 至少实现 `forward`、`predict_value` 与 `build_training_raw_batch_hook`）。
- 添加 `src/lerobot/values/<your_value>/processor_<your_value>.py`，包含 `make_<your_value>_pre_post_processors(...)`。
- 移除/替换 `src/lerobot/configs/value_train.py` 与 `src/lerobot/scripts/lerobot_value_infer.py` 中当前仅针对 `pistar06` 的类型检查。

<a id="value-inference"></a>

### 5) 价值推理

推断价值信号，并将 value/advantage/indicator 写回数据集：

- `value`：当前帧的估计 return-to-go（剩余回报）。
- `advantage`：相对改进信号（越高表示轨迹质量优于基线）。
- `indicator`：由 advantage 二值化得到的训练标签。

单 GPU 模板：

```bash
lerobot-value-infer \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --inference.checkpoint_path=outputs/value_train/<RUN_NAME> \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.value_field=complementary_info.value_<TAG> \
  --acp.advantage_field=complementary_info.advantage_<TAG> \
  --acp.indicator_field=complementary_info.acp_indicator_<TAG> \
  --output_dir=outputs/value_infer/<RUN_NAME> \
  --job_name=<RUN_NAME>.infer
```

多 GPU 模板：

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID_LIST> accelerate launch \
  --multi_gpu \
  --num_processes=<NUM_GPUS> \
  --mixed_precision=bf16 \
  $(which lerobot-value-infer) \
  <VALUE_INFER_ARGS>
```

参数说明：

```bash
--acp.n_step: n 步 advantage 视野（horizon）。
--acp.positive_ratio: advantage 二值化后的正标签比例（例如 0.3 = 每个任务取前 30%）。
```

预期新增的列：

```bash
complementary_info.value_<TAG>
complementary_info.advantage_<TAG>
complementary_info.acp_indicator_<TAG>
```

这些列会被写回由 `--dataset.repo_id` 指定的原始数据集。

<a id="policy-training"></a>

### 6) 策略训练

使用优势条件（advantage-conditioned）标签训练策略。
**策略要求：** 它必须支持 **文本/任务输入**，因为优势条件标签会被注入到 **任务文本（task text）** 中。

单 GPU 模板：

```bash
lerobot-train \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --policy.type=<POLICY_TYPE> \
  --policy.pretrained_path=<POLICY_PRETRAINED_PATH> \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=32 \
  --steps=30000 \
  --acp.enable=true \
  --acp.indicator_field=complementary_info.acp_indicator_<TAG> \
  --acp.indicator_dropout_prob=0.3 \
  --output_dir=outputs/train/<RUN_NAME> \
  --job_name=<RUN_NAME> \
  --wandb.enable=true \
  --policy.push_to_hub=true \
  --policy.repo_id=<HF_USERNAME_OR_ORG>/<POLICY_REPO>
```

`--acp.indicator_dropout_prob` 控制任务文本中标签的丢弃率；`0.3` 有助于同时学习带标签与不带标签两种条件。

重要检查：

- `--acp.indicator_field` 必须在数据集中存在，且为 **二值（`0/1`）**。

多 GPU 模板：

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID_LIST> accelerate launch \
  --multi_gpu \
  --num_processes=<NUM_GPUS> \
  --mixed_precision=bf16 \
  $(which lerobot-train) \
  --batch_size=32/<NUM_GPUS> \
  <POLICY_TRAIN_ARGS>
```

<a id="closed-loop-rollout-and-next-round"></a>

### 7) 闭环 Rollout 与下一轮

以人在回路模式部署训练好的策略，并采集下一轮数据集：

```bash
lerobot-human-inloop-record \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=my_bi_so101_follower \
  --robot.left_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}}' \
  --robot.right_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}, front: {type: intelrealsense, serial_number_or_name: "<REALSENSE_SN>", width: 640, height: 480, fps: 30, warmup_s: 2}}' \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=my_bi_so101_leader \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME_NEXT_ROUND> \
  --dataset.single_task="<YOUR_TASK_DESCRIPTION>" \
  --dataset.num_episodes=<NUM_EPISODES> \
  --dataset.episode_time_s=<EPISODE_SECONDS> \
  --dataset.reset_time_s=<RESET_SECONDS> \
  --dataset.push_to_hub=true \
  --display_data=true \
  --policy.path=<POLICY_CHECKPOINT_OR_HUB_ID> \
  --resume=true
```

数据集续写选项：

- **原地追加：** 保持 `--resume=true`，继续录制到同一个数据集中。
- **合并多轮：** 使用官方数据集编辑器合并多个独立数据集。

```bash
lerobot-edit-dataset \
  --repo_id=<HF_USERNAME_OR_ORG>/<MERGED_DATASET_NAME> \
  --operation.type=merge \
  --operation.repo_ids="['<HF_USERNAME_OR_ORG>/<DATASET_ROUND_1>','<HF_USERNAME_OR_ORG>/<DATASET_ROUND_2>']"
```

相比默认 `lerobot-record` 行为新增的数据属性：

- `complementary_info.policy_action`：每一步的策略输出动作。
- `complementary_info.is_intervention`：当前步是否处于介入状态。
- `complementary_info.state`：介入状态机的状态。
- `complementary_info.collector_policy_id`：步级别的动作来源 ID（`human` 或策略 ID）。
- Episode 元信息 `episode_success`：按 episode 保存的成功/失败标签。

迭代训练循环（抽象）：

```text
[多任务示教数据池]
        |
        v
[针对视觉-语言-动作（VLA）策略的离线 RL 预训练]
        |
        v
[基于示教数据的任务特定初始化 / 微调]
        |
        v
|---- 迭代 k = 1..K ------------------------------------------|
| 1) 部署当前策略 π_k 并采集新的 rollout 数据                  |
| 2) 合并进数据池：D <- D ∪ new_data                          |
| 3) 在 D 上训练价值函数                                       |
| 4) 推断 advantage 并二值化为 indicator 标签                  |
| 5) 训练优势条件策略，得到 π_{k+1}                            |
|-------------------------------------------------------------|
        |
        v
[成功率与吞吐量更优的更强策略]
```

## 模型与数据集

- Hugging Face 模型发布：即将推出
- Hugging Face 数据集发布：即将推出
- 一旦发布，本节将固定标准仓库与精确的版本标签。

## 社区渠道

- 文档：[`docs/README.md`](./docs/README.md)
- GitHub Issues：[创建 issue](https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6/issues)
- 内部维护方：FMC3 Robotics

## 合作单位

FMC3-RobotLab 由 FMC3 Robotics 维护，用于内部机器人学习研究与部署流程。

## 引用

```bibtex
@misc{fmc3robotlab2026,
  title        = {FMC3-RobotLab: FMC3 Robotics Internal Robot Learning Stack},
  author       = {FMC3 Robotics},
  year         = {2026},
  howpublished = {\url{https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6}}
}
```

## 许可证

Apache-2.0。详见 [LICENSE](./LICENSE)。

## 上游致谢

FMC3-RobotLab 基于 LeRobot 与 Evo-RL 构建。对实际机器人接口有影响的上游命令名和包路径会继续保留。
