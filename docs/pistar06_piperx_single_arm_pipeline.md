# Pi*0.6（pistar06）+ ACP 全流程操作文档 — 松灵 PiPER-X 单臂主从臂

本文档给出在 **AgileX（松灵）PiPER-X 单臂、主臂(leader)+从臂(follower) 遥操作** 硬件上，跑通 Evo-RL 离线 RL 闭环的完整命令。算法核心是 **Pi\*0.6 价值函数（`pistar06`）** + **Advantage-Conditioned Policy（ACP）**。

文中所有 CLI 参数均已逐条对照源码核验（每个 flag 都真实存在、嵌套正确）。命令里出现的占位值（数据集名、路径、相机序列号、checkpoint 路径）请按你的实际情况替换，但 **flag 本身不要改**。

> 约定：本文用 `TAG = round1` 表示"第 1 轮数据"。每一轮迭代换一个 TAG（round2、round3…），列名随之变化。
> 约定：数据集父目录统一用 `/home/phl/workspace/dataset/Robot/piperx`。第 1 轮数据集 root 用 `/home/phl/workspace/dataset/Robot/piperx/pickup_round1`，HF 风格 repo_id 用 `fmc3/pickup_round1`。

---

## 0. 整体闭环

```
①采集 ──► ②value训练 ──► ③value推理(回写列) ──► ④ACP策略训练 ──► ⑤部署rollout采下一轮 ──► 合并 ──► 回到①
lerobot-human-     lerobot-       lerobot-              lerobot-train          lerobot-human-
inloop-record      value-train    value-infer          --acp.enable=true      inloop-record
                   (pistar06)     (写 value/advantage/                        --policy.path=...
                                   acp_indicator 列)
```

数据流的关键：

- ① 录出带 `episode_success` 和 `complementary_info.*` 的数据集；
- ② 用 `episode_success` 训练 pistar06 价值函数；
- ③ 把价值函数跑回数据集，**就地写入** `value_*`、`advantage_*`、`acp_indicator_*` 三列（二值 0/1 指示列是关键产物）；
- ④ 用二值指示列做 ACP 条件训练（把 `Advantage: positive/negative` 拼进 task 文本）；
- ⑤ 用新策略再录一轮，合并数据，提高 TAG，回到 ①。

---

## 0.1 环境与硬件前置

```bash
cd /home/phl/workspace/Evo-RL
conda activate evo-rl                 # python 3.10，已 pip install -e ".[smolvla]"
export PATH=/home/phl/miniconda3/envs/evo-rl/bin:$PATH
export PYTHONPATH=src

# 这个入口只在 Evo-RL/evo-rl 环境里有；不要在 /home/phl/workspace/lerobot + lerobot-piperx 里跑。
which lerobot-human-inloop-record
# transformers 必须装好（policies/__init__.py 会 eager import，否则连 teleop/record 都 import 失败）
```

硬件接线（**最高频的错误来源**）：

- 主臂(leader, 手引导) 接 `can_leader`，从臂(follower, 执行) 接 `can_follower`，**绝对不能接反**。
- 两路均为经典 CAN @ 1 Mbps（gs_usb/candleLight 适配器，不支持 CAN-FD）。
- 本机已用 udev 在插入时自动 up CAN，并有 watchdog 守护；正常情况下**不需要** `lerobot-setup-can`。
- 主臂重力补偿用的是去网格化 URDF（`piper_x_description_no_gripper.urdf`），本机已放好替代文件，**不要**盲目 `git lfs pull` 覆盖它。

确认 CAN 在线：

```bash
ip -br link show can_leader can_follower      # 两个都应为 UP
# 若为 down（兜底，手动拉起，1Mbps 经典 CAN）：
sudo ip link set can_follower down; sudo ip link set can_follower type can bitrate 1000000; sudo ip link set can_follower up
sudo ip link set can_leader  down; sudo ip link set can_leader  type can bitrate 1000000; sudo ip link set can_leader  up
timeout 3s candump -L -n 30 can_follower      # 从臂持续有帧
timeout 5s candump -L can_leader              # 主臂仅在你晃动它时才发帧
```

---

## 0.2 遥操作自检（必过项，不录制）

正式采集前，先确认主从臂能跟随。启动后在 `first_action_timeout_s` 内**轻轻晃动主臂**让它发出第一帧。

```bash
lerobot-teleoperate \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --teleop.type=piperx_leader \
  --teleop.port=can_leader \
  --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false \
  --teleop.manual_control=true \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60
```

- `--robot.speed_ratio` 取值 0–100，先用 **20** 保命，确认无误再调高。
- 若主臂下垂/扛不住自重，加重力补偿微调（每次小步抬高 tx_ratio：1.0 → 1.15 → 1.3）：
  `--teleop.gravity_comp_tx_ratio="[1.15,1.15,1.15,1.15,1.15,1.15]"`（必须 6 个值）、`--teleop.gravity_comp_torque_limit=12`。
- 若报 "did not report enabled state"：主臂没上电/没进 0xFC 从动模式，或只在移动时发帧 → 保留 `--teleop.allow_missing_ctrl_mode_on_connect=true`，并在超时窗口内推动主臂，必要时 `--teleop.enable_timeout_s=10`。
- 退出：`Ctrl-C`。

`piperx_leader`/`piperx_follower` 与普通 `piper_leader`/`piper_follower` 的区别仅在重力补偿默认 tx_ratio（1.0 vs 0.2）。**PiPER-X 一律用 `piperx_*`。**

---

## 1. 采集（`lerobot-human-inloop-record`）

第 1 轮纯人工遥操作采集（不挂策略）。这是 `lerobot-record` 的封装，额外强制开启：逐帧 `complementary_info.*` 列 + 每集 `episode_success`（默认 `failure`，靠热键标成 `success`）。

> 强烈建议**带相机录制**：pistar06 价值函数用 SigLIP 视觉、smolvla 也吃 `observation.images.*`，没相机这两步会很弱。下例相机为本机实际的 top/left_wrist 双 RealSense，按你的序列号改。

```bash
cd /home/phl/workspace/Evo-RL
conda activate evo-rl
export PYTHONPATH=src

lerobot-human-inloop-record \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --robot.cameras='{ top: {type: intelrealsense, serial_number_or_name: "420222072816", width: 640, height: 480, fps: 30, warmup_s: 2}, left_wrist: {type: intelrealsense, serial_number_or_name: "347522071712", width: 640, height: 480, fps: 30, warmup_s: 2}}' \
  --teleop.type=piperx_leader \
  --teleop.port=can_leader \
  --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false \
  --teleop.manual_control=false \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60 \
  --dataset.repo_id=fmc3/pickup_round1 \
  --dataset.single_task="Pull the red phone out from the right side of the tray and insert it into the left side" \
  --dataset.num_episodes=20 \
  --dataset.fps=30 \
  --dataset.episode_time_s=30 \
  --dataset.reset_time_s=10 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1 \
  --dataset.video=true \
  --dataset.vcodec=h264 \
  --dataset.push_to_hub=false \
  --display_data=true \
  --display_compressed_images=true
```

**录制热键**：

| 键      | 作用                         |
| ------- | ---------------------------- |
| `i`   | 切换人工接管（intervention） |
| `s`   | 标记成功并结束本集           |
| `f`   | 标记失败并结束本集           |
| `→`  | 提前结束整段循环             |
| `←`  | 重录上一集                   |
| `Esc` | 终止整个会话                 |

**产出列**（喂给后续阶段）：

- `complementary_info.policy_action` / `is_intervention` / `state` / `collector_policy_id`（本轮纯人工 → 都是 `human`）
- 每集 `episode_success` ∈ {`success`,`failure`}，默认 `failure`（按热键 `s`/`f` 覆盖）。

注意：

- `--teleop.*` 必填，缺了会直接报错（封装强制要求 teleop）。
- 若 `--dataset.root` 已存在会报错；续录用 `--resume=true`。
- 本轮是纯人工，不要开 `--acp_inference.*`（那是挂策略时才用）。

### 1.1 本机 round1_300 实跑记录

本轮实际数据集：

- `repo_id`: `fmc3/pickup_round1_300`
- `root`: `/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300`
- 任务文本：`Pull the red phone out from the right side of the tray and insert it into the left side`
- 相机：`top=420222072816`、`left_wrist=347522071712`
- 数据检查结果：`201 episodes / 68638 frames`，其中 `success=157`、`failure=44`、`unlabeled=0`。

续录到约 200 条时使用的命令如下。注意这里用 `python -m` 写法，不依赖 `lerobot-human-inloop-record` 是否已经装进当前 shell 的 `PATH`。

```bash
cd /home/phl/workspace/Evo-RL
conda activate evo-rl
export PATH=/home/phl/miniconda3/envs/evo-rl/bin:$PATH

PYTHONPATH=src /home/phl/miniconda3/envs/evo-rl/bin/python -m lerobot.scripts.lerobot_human_inloop_record \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --robot.cameras='{ top: {type: intelrealsense, serial_number_or_name: "420222072816", width: 640, height: 480, fps: 30, warmup_s: 8}, left_wrist: {type: intelrealsense, serial_number_or_name: "347522071712", width: 640, height: 480, fps: 30, warmup_s: 8}}' \
  --teleop.type=piperx_leader \
  --teleop.port=can_leader \
  --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false \
  --teleop.manual_control=false \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60 \
  --dataset.repo_id=fmc3/pickup_round1_300 \
  --dataset.single_task="Pull the red phone out from the right side of the tray and insert it into the left side" \
  --dataset.num_episodes=200 \
  --dataset.fps=30 \
  --dataset.episode_time_s=30 \
  --dataset.reset_time_s=5 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300 \
  --dataset.video=true \
  --dataset.vcodec=h264 \
  --dataset.push_to_hub=false \
  --resume=true \
  --display_data=true \
  --display_compressed_images=true
```

数据集健康检查命令：

```bash
cd /home/phl/workspace/Evo-RL
conda activate evo-rl
export PATH=/home/phl/miniconda3/envs/evo-rl/bin:$PATH

PYTHONPATH=src lerobot-dataset-report \
  --dataset /home/phl/workspace/dataset/Robot/piperx/pickup_round1_300
```

本轮报告摘要：

```text
declared totals: episodes=201, frames=68638, tasks=1
actual totals: episodes=201, frames=68638
episode length (seconds): mean=11.38, min=6.53, max=16.07
counts: success=157, failure=44, unlabeled=0
success ratio (all episodes): 0.7811
observation.images.top: dtype=video, shape=[480, 640, 3]
observation.images.left_wrist: dtype=video, shape=[480, 640, 3]
```

如果 report 入口报循环 import，确认 `src/lerobot/configs/__init__.py` 使用惰性导出 `PreTrainedConfig`；本仓库已修过该问题，并有回归测试 `tests/test_config_imports.py`。

---

## 2. value 训练（`lerobot-value-train`，pistar06）

用第 1 轮数据训练 Pi\*0.6 价值函数。该阶段**与 CAN/硬件无关**，纯在训练机上跑数据集。`--value.type` 被硬校验为 `pistar06`（目前唯一支持的类型）。

> 首次运行会从 HF 下载两个骨干：`google/siglip-so400m-patch14-384`（视觉）和 `google/gemma-3-270m`（语言）。离线机器需先把它们放进 HF 缓存，或用 `--value.vision_repo_id` / `--value.language_repo_id` 指向本地路径。

```bash
lerobot-value-train \
  --dataset.repo_id=fmc3/pickup_round1 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1 \
  --value.type=pistar06 \
  --value.device=cuda \
  --value.push_to_hub=false \
  --targets.success_field=episode_success \
  --targets.default_success=failure \
  --targets.c_fail_coef=1.0 \
  --batch_size=64 \
  --steps=8000 \
  --num_workers=4 \
  --save_freq=4000 \
  --log_freq=200 \
  --seed=1000 \
  --output_dir=outputs/value_train/pickup_round1_pistar06
```

多卡（accelerate）：

```bash
accelerate launch --multi_gpu --num_processes=2 $(which lerobot-value-train) \
  --dataset.repo_id=fmc3/pickup_round1 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1 \
  --value.type=pistar06 --value.device=cuda \
  --batch_size=64 --steps=8000 \
  --output_dir=outputs/value_train/pickup_round1_pistar06_2gpu
```

（有效 batch = `batch_size × num_processes`。）

**产出**：`outputs/value_train/pickup_round1_pistar06/checkpoints/<step>/`，并维护一个 `last` 软链；同时写 `value_train_config.json`（resume 时用）。**本阶段不修改数据集**。

注意：

- 数据集必须含成功字段（默认 `episode_success`），训练目标由它在线重建。
- `--value.push_to_hub` 在 pistar06 里**默认就是 False**（覆盖了基类默认），所以上面那行可省；若设 true 则必须给 `--value.repo_id`。
- `--output_dir` 已存在会报 `FileExistsError`，换新目录或 `--resume` + `--config_path`。
- 显存吃紧可加 `--value.use_gradient_checkpointing=true`、`--value.dtype=bfloat16`、`--value.freeze_vision_encoder=true`。

### 2.1 本机 round1_300 value 训练记录

本机已把 pistar06 依赖的两个骨干下载到：

```text
/home/phl/workspace/model/google/siglip-so400m-patch14-384
/home/phl/workspace/model/google/gemma-3-270m
```

下载命令：

```bash
cd /home/phl/workspace/Evo-RL
conda activate evo-rl
export PATH=/home/phl/miniconda3/envs/evo-rl/bin:$PATH

mkdir -p /home/phl/workspace/model/google

hf download google/siglip-so400m-patch14-384 \
  --repo-type model \
  --local-dir /home/phl/workspace/model/google/siglip-so400m-patch14-384 \
  --max-workers 8

hf download google/gemma-3-270m \
  --repo-type model \
  --local-dir /home/phl/workspace/model/google/gemma-3-270m \
  --max-workers 8
```

依赖补充：

```bash
/home/phl/miniconda3/envs/evo-rl/bin/python -m pip install sentencepiece
```

模型加载自检：

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/evo-rl/bin/python - <<'PY'
from transformers import AutoConfig, AutoImageProcessor, AutoTokenizer
siglip = "/home/phl/workspace/model/google/siglip-so400m-patch14-384"
gemma = "/home/phl/workspace/model/google/gemma-3-270m"
print("siglip config", AutoConfig.from_pretrained(siglip).model_type)
print("siglip image processor", type(AutoImageProcessor.from_pretrained(siglip)).__name__)
print("siglip tokenizer", type(AutoTokenizer.from_pretrained(siglip)).__name__)
print("gemma config", AutoConfig.from_pretrained(gemma).model_type)
print("gemma tokenizer", type(AutoTokenizer.from_pretrained(gemma)).__name__)
PY
```

期望输出：

```text
siglip config siglip
siglip image processor SiglipImageProcessor
siglip tokenizer SiglipTokenizer
gemma config gemma3_text
gemma tokenizer GemmaTokenizerFast
```

#### 不推荐：全量反传 benchmark

下面这个配置能启动，但在 RTX 4090 48GB 上 OOM：

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/evo-rl/bin/python -m lerobot.scripts.lerobot_value_train \
  --dataset.repo_id=fmc3/pickup_round1_300 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300 \
  --value.type=pistar06 \
  --value.vision_repo_id=/home/phl/workspace/model/google/siglip-so400m-patch14-384 \
  --value.language_repo_id=/home/phl/workspace/model/google/gemma-3-270m \
  --value.device=cuda \
  --value.dtype=bfloat16 \
  --value.push_to_hub=false \
  --targets.success_field=episode_success \
  --targets.default_success=failure \
  --targets.c_fail_coef=1.0 \
  --batch_size=64 \
  --steps=200 \
  --num_workers=4 \
  --save_freq=200 \
  --log_freq=20 \
  --seed=1000 \
  --output_dir=outputs/value_train/pickup_round1_300_pistar06_bench
```

OOM 关键信息：

```text
num_learnable_params=1147607163 (1B)
torch.OutOfMemoryError: CUDA out of memory
```

原因：项目默认 `freeze_vision_encoder=false` 且 `freeze_language_model=false`，即全量训练 SigLIP + Gemma + value head。之前的 batch64 全量训练在本机 48GB 显存上 OOM，因此本机脚本改为**不冻结 + gradient checkpointing + 小 batch**；如果换到更大显存机器，可以把 batch 调回 32/64。

#### 推荐：项目默认全量微调 benchmark

先跑 200 step 测速：

```bash
cd /home/phl/workspace/Evo-RL
conda activate evo-rl
export PATH=/home/phl/miniconda3/envs/evo-rl/bin:$PATH

PYTHONPATH=src /home/phl/miniconda3/envs/evo-rl/bin/python -m lerobot.scripts.lerobot_value_train \
  --dataset.repo_id=fmc3/pickup_round1_300 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300 \
  --value.type=pistar06 \
  --value.vision_repo_id=/home/phl/workspace/model/google/siglip-so400m-patch14-384 \
  --value.language_repo_id=/home/phl/workspace/model/google/gemma-3-270m \
  --value.device=cuda \
  --value.dtype=bfloat16 \
  --value.freeze_vision_encoder=false \
  --value.freeze_language_model=false \
  --value.use_gradient_checkpointing=true \
  --value.push_to_hub=false \
  --targets.success_field=episode_success \
  --targets.default_success=failure \
  --targets.c_fail_coef=1.0 \
  --batch_size=8 \
  --steps=200 \
  --num_workers=4 \
  --save_freq=200 \
  --log_freq=20 \
  --seed=1000 \
  --output_dir=outputs/value_train/pickup_round1_300_pistar06_bench_full
```

若 200 step 正常，再跑正式版：

```bash
cd /home/phl/workspace/Evo-RL
conda activate evo-rl
export PATH=/home/phl/miniconda3/envs/evo-rl/bin:$PATH

PYTHONPATH=src /home/phl/miniconda3/envs/evo-rl/bin/python -m lerobot.scripts.lerobot_value_train \
  --dataset.repo_id=fmc3/pickup_round1_300 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300 \
  --value.type=pistar06 \
  --value.vision_repo_id=/home/phl/workspace/model/google/siglip-so400m-patch14-384 \
  --value.language_repo_id=/home/phl/workspace/model/google/gemma-3-270m \
  --value.device=cuda \
  --value.dtype=bfloat16 \
  --value.freeze_vision_encoder=false \
  --value.freeze_language_model=false \
  --value.use_gradient_checkpointing=true \
  --value.push_to_hub=false \
  --targets.success_field=episode_success \
  --targets.default_success=failure \
  --targets.c_fail_coef=1.0 \
  --batch_size=8 \
  --steps=8000 \
  --num_workers=4 \
  --save_freq=4000 \
  --log_freq=200 \
  --seed=1000 \
  --output_dir=outputs/value_train/pickup_round1_300_pistar06_full
```

正式版产物：

```text
outputs/value_train/pickup_round1_300_pistar06_full/checkpoints/<step>/
outputs/value_train/pickup_round1_300_pistar06_full/checkpoints/last/
outputs/value_train/pickup_round1_300_pistar06_full/value_train_config.json
```

迁移到另一台训练机时，除代码仓库外还要带上：

```text
/home/phl/workspace/model/google/siglip-so400m-patch14-384
/home/phl/workspace/model/google/gemma-3-270m
/home/phl/workspace/dataset/Robot/piperx/pickup_round1_300
```

---

## 3. value 推理回写（`lerobot-value-infer`）

把训练好的价值函数跑回数据集，**就地写入**三列。开 `--acp.enable=true` 才会算并写 advantage / 二值指示列。

> ⚠️ **列名不会自动加 TAG！** 三个 `--acp.*_field` 的默认值是 `complementary_info.value` / `.advantage` / `.acp_indicator`（无后缀）。要得到带轮次后缀（如 `_round1`）的列，**必须显式覆盖**这三个 flag。下游策略训练要用同一个列名，所以这里定的名字一定要记住。

```bash
lerobot-value-infer \
  --dataset.repo_id=fmc3/pickup_round1 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1 \
  --dataset.success_field=episode_success \
  --dataset.default_success=failure \
  --inference.checkpoint_path=outputs/value_train/pickup_round1_pistar06/checkpoints \
  --inference.checkpoint_ref=last \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --runtime.num_workers=4 \
  --acp.enable=true \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.force_intervention_positive=true \
  --acp.c_fail_coef=1.0 \
  --acp.intervention_field=complementary_info.is_intervention \
  --acp.value_field=complementary_info.value_round1 \
  --acp.advantage_field=complementary_info.advantage_round1 \
  --acp.indicator_field=complementary_info.acp_indicator_round1 \
  --seed=1000
```

**产出（就地写进 `<root>/data/chunk-*/file-*.parquet`）**：

- `complementary_info.value_round1`（float32）
- `complementary_info.advantage_round1`（float32）
- `complementary_info.acp_indicator_round1`（**int64，严格 0/1**）← ACP 训练的输入
- 日志里会打印实际正例比例 `positive_ratio_observed`。

参数含义：

- `--acp.n_step`：advantage 的 n 步自举地平线。
- `--acp.positive_ratio`：**按 task 分组**取 top-K 比例为正例（阈值=该 task advantage 的 `1-positive_ratio` 分位数），不是全局比例。
- `--acp.force_intervention_positive=true`：人工接管帧（`is_intervention>0.5`）强制 indicator=1，会把实际正例比例顶高。

注意：

- 这里**没有** `--value.type` flag；只支持 pistar06 是靠对 checkpoint 配置做 `isinstance(Pistar06Config)` 校验。
- 写回是**原地改 parquet**，先备份数据集再跑。
- `--acp.enable=false` 时不做推理（只复用已有 value 列做可视化），advantage/indicator 列也不会写。

---

## 4. ACP 策略训练（`lerobot-train --acp.enable=true`）

用上一步写好的**二值指示列**训练 advantage-conditioned 策略。`ACPPromptHook` 逐 batch 读该列，把 `\nAdvantage: positive` 或 `\nAdvantage: negative` 拼到 `batch["task"]` 文本后再前向。**因此策略必须支持 task/文本输入**——单臂推荐 `smolvla`（最轻的文本条件 VLA），其它可选 `pi0`/`pi05`/`pi0_fast`。

> 🔗 **列名必须和第 3 步一致**：这里的 `--acp.indicator_field` 要 = 第 3 步写出的 `complementary_info.acp_indicator_round1`。用默认 `complementary_info.acp_indicator` 会因找不到列直接 KeyError。

```bash
lerobot-train \
  --policy.type=smolvla \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id=fmc3/pickup_round1 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1 \
  --acp.enable=true \
  --acp.indicator_field=complementary_info.acp_indicator_round1 \
  --acp.indicator_dropout_prob=0.1 \
  --batch_size=64 \
  --steps=20000 \
  --num_workers=4 \
  --save_freq=5000 \
  --log_freq=200 \
  --output_dir=/home/phl/workspace/Evo-RL/outputs/train/piperx_acp_round1 \
  --job_name=piperx_acp_round1 \
  --wandb.enable=false
```

多卡：

```bash
accelerate launch --multi_gpu --num_processes=2 $(which lerobot-train) \
  --policy.type=smolvla --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=fmc3/pickup_round1 --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round1 \
  --acp.enable=true \
  --acp.indicator_field=complementary_info.acp_indicator_round1 \
  --acp.indicator_dropout_prob=0.1 \
  --batch_size=32 --steps=20000 --save_freq=5000 \
  --output_dir=/home/phl/workspace/Evo-RL/outputs/train/piperx_acp_round1_mg
```

（`--batch_size=32 --num_processes=2` → 有效 batch 64。）

参数含义：

- `--acp.indicator_dropout_prob=0.1`：以 10% 概率**不打标签**，让策略同时学会"带条件"和"不带条件"的行为。范围 [0,1]。
- 训练开始会打印 `ACP indicator stats(... ratio=... positive=...)` 和第一条 `First policy prompt (task): ...`（可肉眼确认标签确实拼进了 prompt）。

注意：

- 指示列必须是 **1 维 int 0/1**；bool/float/非 {0,1} 都会被 `acp_hook` 直接抛错。
- 别选 `act`/`diffusion`/`vqbet`/`tdmpc`——它们不吃 task 文本，ACP 标签会失效。
- `--policy.push_to_hub` 默认 True；本地跑务必 `=false`，否则要给 `--policy.repo_id`。
- `--output_dir` 已存在会报错，除非 `--resume=true`。
- smolvla 默认 `chunk_size=50`、`n_action_steps=50`、`optimizer_lr=1e-4`、`train_expert_only=true`、`freeze_vision_encoder=true`；按显存调 `--batch_size`。

---

## 5. 部署 rollout → 合并 → 下一轮（闭环）

用训练好的策略再录一轮，人随时用 `i` 键接管纠错（接管帧在第 3 步会被 `force_intervention_positive` 强制为正例）：

```bash
lerobot-human-inloop-record \
  --robot.type=piperx_follower --robot.port=can_follower --robot.id=my_piperx_follower \
  --robot.require_calibration=false --robot.speed_ratio=20 \
  --robot.cameras='{ top: {type: intelrealsense, serial_number_or_name: "420222072816", width: 640, height: 480, fps: 30, warmup_s: 2}, left_wrist: {type: intelrealsense, serial_number_or_name: "347522071712", width: 640, height: 480, fps: 30, warmup_s: 2}}' \
  --teleop.type=piperx_leader --teleop.port=can_leader --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false --teleop.manual_control=false \
  --teleop.allow_missing_ctrl_mode_on_connect=true --teleop.first_action_timeout_s=60 \
  --policy.path=/home/phl/workspace/Evo-RL/outputs/train/piperx_acp_round1/checkpoints/last/pretrained_model \
  --dataset.repo_id=fmc3/pickup_round2 \
  --dataset.single_task="Pull the red phone out from the right side of the tray and insert it into the left side" \
  --dataset.num_episodes=20 --dataset.fps=30 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/pickup_round2 \
  --dataset.push_to_hub=false
```

然后：

1. 用 `lerobot-edit-dataset` 合并 round1 + round2（同 task/prompt）——参考仓库的 edit-lerobot-datasets 流程。
2. 把 TAG 提到 `round2`，重跑第 2、3、4 步（value 训练 → 推理回写 `*_round2` 列 → ACP 训练 `--acp.indicator_field=complementary_info.acp_indicator_round2`）。
3. 重复，直到成功率收敛。

---

## 附录：本流程"会咬人"的点

1. **主从臂别接反**：`--teleop.port=can_leader`（手引导）、`--robot.port=can_follower`（执行）。接反会静默失效。
2. **TAG 列名三处一致**：第 3 步写 `complementary_info.acp_indicator_<TAG>` → 第 4 步 `--acp.indicator_field` 必须填同一个名字。列名不会自动带后缀。
3. **指示列必须 int 0/1**：不要把它后处理成 float。
4. **value-infer 原地改 parquet**：跑前备份数据集。
5. **录制必须带相机**：value(SigLIP) 和 smolvla 都吃 `observation.images.*`。
6. **`--value.type` 只在 value-train 存在**，value-infer/lerobot-train 里没有这个 flag。
7. **HF 缓存**：value-train 首次会拉 SigLIP + Gemma；smolvla 会拉 `lerobot/smolvla_base`。离线机先预热缓存。
8. **`require_calibration=false`** 要用真 bool（`=false`），不是字符串。

## 附录：阶段 ↔ CLI ↔ 关键 flag 速查

| 阶段           | 命令                            | 关键 flag                                                                                                   |
| -------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| 采集           | `lerobot-human-inloop-record` | `--robot.type=piperx_follower` `--teleop.type=piperx_leader` `--dataset.*`                            |
| value 训练     | `lerobot-value-train`         | `--value.type=pistar06` `--targets.success_field` `--output_dir`                                      |
| value 推理回写 | `lerobot-value-infer`         | `--acp.enable=true` `--acp.n_step` `--acp.positive_ratio` `--acp.{value,advantage,indicator}_field` |
| ACP 策略训练   | `lerobot-train`               | `--acp.enable=true` `--acp.indicator_field` `--acp.indicator_dropout_prob` `--policy.type=smolvla`  |
| rollout        | `lerobot-human-inloop-record` | `--policy.path=...`（其余同采集）                                                                         |
