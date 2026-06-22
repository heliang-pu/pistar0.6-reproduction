# Evo-RL PiPER-X 使用流程(本机定制版)

> 面向你这台机器:`evo-rl` 环境、PiPER-X 单臂主从、CAN `can_leader`/`can_follower`、双 RealSense(top `420222072816` + left_wrist `347522071712`)。
> 改参数集中在 [`env.sh`](./env.sh),脚本直接 `bash` 跑。

整条闭环:**采集 → 回放质检 → 训价值 → 价值推理 → 训策略(ACP)→ 部署采下一轮 → 合并 → 循环变强**。
先把 **第 0~2 步(遥操+采集)** 跑通即可,后面步骤是把数据变成更强策略。

| 脚本 | 步骤 | 说明 |
|------|------|------|
| `01_verify_teleop.sh` | 0 | 遥操自检 |
| `02_collect_data.sh` | 1 | 人工采集 |
| `03_dataset_report.sh` | 2 | 数据质检 |
| `04_replay.sh` | 3(可选) | 回放 episode 目测 |
| `05_value_train_full.sh` | 4 | Pi*0.6 价值训练 |
| `06_value_infer.sh` | 5 | 价值推理回写列 |
| `07_policy_train_acp.sh` | 6 | ACP 策略训练 |
| `08_rollout_round2_hil.sh` | 7 | 挂策略采下一轮 |
| `09_merge_datasets.sh` | 8 | 合并多轮数据集 |

---

## 第 0 步:开机准备(每次都做)

```bash
# 1) 激活环境
source /home/phl/miniconda3/etc/profile.d/conda.sh && conda activate evo-rl

# 2) 确认 CAN 已自动激活(应都是 UP;插上即自动起,无需再 setup-can)
ip -br link show can_leader can_follower

# 3) 确认两臂硬件:都上电、都在 0xFC(follower/motion-output)模式、固件 ≥ 1.8.5
#    主臂接 can_leader,从臂接 can_follower(别接反!)
```

---

## 第 1 步:先验证遥操(不录数据,必须先过这关)⭐

```bash
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/01_verify_teleop.sh
```

- 手扶主臂,看从臂是否实时跟随；这一步验证主臂作为输入能被读取,不代表策略阶段主臂已能作为 0xFC 输出臂跟随策略。
- 跟随正常 → `Ctrl-C` 退出,进第 2 步。
- **若报 `Piper leader did not report enabled state` / `Failed to switch ... manual-control`**(你之前就卡在这)→ 见文末「主臂未使能」排查。**这关不过,采的数据是无效的。**
- HIL 现在默认是松灵推荐的 `linked_teaching`:策略阶段后臂跟随 policy，此时后臂物理示教灯必须灭；按 `i` 后再按后臂物理示教按钮接管，软件读 `GetArmJointMsgs()` 转发给前臂，不发 MIT 重补力矩。

---

## 第 2 步:采集数据

1. 编辑 [`env.sh`](./env.sh) 的 ★必改★ 段:`HF_REPO`、`TASK`、`DATASET_ROOT`(每个新数据集换个名)、`NUM_EPISODES`。
2. 跑:

```bash
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/02_collect_data.sh
```

录制热键:

| 键 | 作用 |
|---|---|
| `i` | 干预切换(策略↔手动接管) |
| `s` | 标记**成功**并结束本条 |
| `f` | 标记**失败**并结束本条 |
| `→` | 提前结束本条 |
| `←` | 重录本条 |
| `Esc` | 停止整次采集 |

> 每条都用 `s`/`f` 如实标成功/失败——这是后面价值函数的关键输入。

采完质检:

```bash
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/03_dataset_report.sh
```
看:条数、每条长度、成功率、特征 schema 是否含 `complementary_info.*` 和 `episode_success`。

---

## 第 3 步(可选):回放质检

在机械臂上回放某条 episode,目测动作轨迹是否合理:

```bash
# 默认回放 episode 0
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/04_replay.sh

# 指定 episode
REPLAY_EPISODE=5 bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/04_replay.sh
```

---

## 第 4 步:训练价值函数(需要 GPU)

```bash
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/05_value_train_full.sh
```

这两个脚本都从 [`env.sh`](./env.sh) 读取配置:

| 变量 | 作用 |
|---|---|
| `HF_REPO` / `DATASET_ROOT` | 训练哪个数据集 |
| `VALUE_VISION_REPO_ID` | 本地 SigLIP 路径 |
| `VALUE_LANGUAGE_REPO_ID` | 本地 Gemma 路径 |
| `VALUE_BATCH_SIZE` | 默认 8;全量微调吃显存,大显存机器可调 32/64 |
| `VALUE_BENCH_OUTPUT_DIR` | 200 step 冒烟输出目录 |
| `VALUE_OUTPUT_DIR` | 正式训练输出目录 |
| `VALUE_FREEZE_VISION_ENCODER` | 默认 false,按项目默认不冻结视觉骨干 |
| `VALUE_FREEZE_LANGUAGE_MODEL` | 默认 false,按项目默认不冻结语言骨干 |
| `VALUE_USE_GRADIENT_CHECKPOINTING` | 默认 true,降低全量微调显存占用 |

注意:输出目录已有 `checkpoints/last` 时脚本会提示已有结果并退出 0;如果目录存在但没有 `checkpoints/last`,会停下让你检查半截输出。要重跑就先改 `VALUE_*_OUTPUT_DIR`。

---

## 第 5 步:价值推理(把 value/advantage/indicator 写回数据集)

> ⚠️ 原地修改 parquet,跑前先备份数据集。在 `env.sh` 设好 `VALUE_INFER_TAG`(默认 `round1`)后:

```bash
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/06_value_infer.sh
```

或手动指定 TAG：

```bash
VALUE_INFER_TAG=round1 bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/06_value_infer.sh
```

等价的手动命令(原 USAGE 内容，供参考)：

```bash
lerobot-value-infer \
  --dataset.repo_id=<HF_REPO> \
  --dataset.root=<DATASET_ROOT> \
  --inference.checkpoint_path=outputs/value_train/r1 \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.value_field=complementary_info.value_r1 \
  --acp.advantage_field=complementary_info.advantage_r1 \
  --acp.indicator_field=complementary_info.acp_indicator_r1 \
  --output_dir=outputs/value_infer/r1 \
  --job_name=r1.infer
```
- `positive_ratio=0.3`:每个任务取 advantage 前 30% 标为 positive(1)。
- 跑完数据集会多出 `complementary_info.value_r1 / advantage_r1 / acp_indicator_r1` 三列。
- ⚠️ **记住 `acp_indicator_r1` 这个名字**,第 5 步要用同一个。

---

## 第 6 步:ACP 策略训练(需要 GPU)

在 `env.sh` 确认 `POLICY_TYPE`/`POLICY_PRETRAINED_PATH`/`POLICY_TRAIN_STEPS`，indicator_field 自动从 `VALUE_INFER_TAG` 构造:

```bash
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/07_policy_train_acp.sh
```

策略 checkpoint 产出在 `outputs/train/piperx_acp_<TAG>/checkpoints/last/pretrained_model`，供第 7 步 rollout 使用。

---

## 第 6 步详情:训练优势条件化策略(ACP,需要 GPU)

策略**必须支持文本/task 输入**(如 smolvla、pi05)。若没装对应 extra:`pip install -e ".[smolvla]"`。

```bash
lerobot-train \
  --dataset.repo_id=<HF_REPO> \
  --dataset.root=<DATASET_ROOT> \
  --policy.type=smolvla \
  --policy.pretrained_path=<预训练权重路径或Hub id> \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=32 \
  --steps=30000 \
  --acp.enable=true \
  --acp.indicator_field=complementary_info.acp_indicator_r1 \
  --acp.indicator_dropout_prob=0.3 \
  --output_dir=outputs/train/policy_r1 \
  --job_name=policy_r1 \
  --wandb.enable=false
```
- `--acp.indicator_field` 必须 = 第 4 步写的那个,且是二值 0/1。
- `indicator_dropout_prob=0.3`:30% 概率不打标签,让策略同时学带/不带标签。

---

## 第 7 步:闭环部署 + 采下一轮(rollout)

在 `env.sh` 的「★第 7 步★」段确认 `POLICY_PATH`/`ROLLOUT_*`，然后:

```bash
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/08_rollout_round2_hil.sh
```

采完后合并多轮数据集:

```bash
# 在 env.sh 设好 MERGE_SOURCE_REPO_IDS 和 MERGE_REPO_ID
bash /home/phl/workspace/fmc3-robotlab/piper_x_runs/09_merge_datasets.sh
```

合并完成后把 `HF_REPO`/`DATASET_ROOT` 改成合并后数据集，提高 `VALUE_INFER_TAG`（round2、round3…），回到第 4 步重跑。一轮比一轮强。

---

## 常见问题速查

**① 主臂未使能(`Piper leader did not report enabled state` / `Failed to switch manual-control to True`)** ← 你当前的坎
- 主臂没上电 / 不在 **0xFC follower 模式**(如果被切成 0xFA master/teaching 角色会拒收策略输出) → 切回 0xFC、确认固件 ≥ 1.8.5。
- 主臂只有"动起来"才发 CAN 帧 → 连接后**轻推一下主臂**;或加 `--teleop.allow_missing_ctrl_mode_on_connect=true`(脚本里 record 已带类似处理,teleop 可手动加)。
- 看 CAN 有没有帧:`candump can_leader`(手扶主臂时应有数据流)。
- enable 超时:加 `--teleop.enable_timeout_s=10`。
- **接反**:`teleop.port` 必须是手扶的主臂(can_leader),`robot.port` 是从臂(can_follower)。

**② CAN 没 UP**:`sudo systemctl status can-watchdog`(看门狗应在跑);或重插 USB-CAN;手动 `sudo /usr/local/bin/can_up.sh can_leader`。

**③ `FileExistsError: ... 数据集目录已存在`**:换 `env.sh` 里的 `DATASET_ROOT`/`HF_REPO` 名,或删掉旧目录。

**④ 按 `i` 后主臂下垂/扶不住**:默认 `linked_teaching` 需要按后臂物理示教按钮；只有显式改成 `LEADER_MANUAL_CONTROL_MODE=gravity_comp` 时，才调 `GRAV_TX_RATIO` / `GRAV_TORQUE_LIMIT`。

**⑤ 策略阶段主臂不跟着动**:确认后臂物理示教灯是灭的，并且启动输出里有 `command_high_follow=true`。绿灯只在按 `i` 接管后打开。

**⑥ LFS / piper_x URDF**:已用 AgileX 官方惯性绕过,无需 `git lfs pull`(上游配额封锁,拉不动也没关系)。
