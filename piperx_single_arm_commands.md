# PiperX Single-Arm Commands

Date: 2026-06-16

Environment:

```bash
cd /home/phl/workspace/fmc3-robotlab
export PYTHONPATH=src
PYTHON=/home/phl/miniconda3/envs/lerobot/bin/python
```

CAN interfaces used in this setup:

- Follower arm: `can_follower`
- Leader arm: `can_leader`

## Check CAN

```bash
ip -details -statistics link show type can
```

If the CAN interfaces are down after reconnecting USB-CAN adapters:

```bash
sudo ip link set can_follower down
sudo ip link set can_follower type can bitrate 1000000
sudo ip link set can_follower up

sudo ip link set can_leader down
sudo ip link set can_leader type can bitrate 1000000
sudo ip link set can_leader up
```

Follower should continuously publish frames:

```bash
timeout 3s candump -L -n 30 can_follower
```

Leader may only publish frames while moving:

```bash
timeout 5s candump -L can_leader
```

## Teleoperate

```bash
cd /home/phl/workspace/fmc3-robotlab

PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_teleoperate \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --teleop.type=piperx_leader \
  --teleop.port=can_leader \
  --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false \
  --teleop.manual_control=false \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60
```

After startup, gently move the leader arm within 60 seconds so it publishes the first CAN frame.

## Record

Dataset used:

```text
phl/piperx_single_test_001
```

Record more episodes into the same dataset:

```bash
cd /home/phl/workspace/fmc3-robotlab

PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_record \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --teleop.type=piperx_leader \
  --teleop.port=can_leader \
  --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false \
  --teleop.manual_control=false \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60 \
  --dataset.repo_id=phl/piperx_single_test_001 \
  --dataset.single_task="teleoperate piperx single arm" \
  --dataset.num_episodes=5 \
  --dataset.episode_time_s=30 \
  --dataset.reset_time_s=10 \
  --dataset.fps=30 \
  --dataset.push_to_hub=false \
  --dataset.video=false \
  --resume=true \
  --display_data=false
```

## Record With Two Cameras

Current camera mapping from `lerobot-find-cameras realsense` preview images:

- Top camera: `420222072816` (D435I, currently USB 2.1, tested at 640x480@30)
- Wrist camera: `347522071712` (D435, currently USB 3.2, supports 640x480@30)

If the views are reversed, swap the two serial numbers in the command.
If recording drops frames or fails to start, either move the top camera to a USB 3 port or change both camera fps values and `--dataset.fps` back to 15.

```bash
cd /home/phl/workspace/fmc3-robotlab

PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_record \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --robot.cameras='{ top: {type: intelrealsense, serial_number_or_name: "420222072816", width: 640, height: 480, fps: 30, warmup_s: 2}, wrist: {type: intelrealsense, serial_number_or_name: "347522071712", width: 640, height: 480, fps: 30, warmup_s: 2}}' \
  --teleop.type=piperx_leader \
  --teleop.port=can_leader \
  --teleop.id=my_piperx_leader \
  --teleop.require_calibration=false \
  --teleop.manual_control=false \
  --teleop.allow_missing_ctrl_mode_on_connect=true \
  --teleop.first_action_timeout_s=60 \
  --dataset.repo_id=phl/piperx_single_cam_test_001 \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx/piperx_single_cam_test_001 \
  --dataset.single_task="teleoperate piperx single arm with top and wrist cameras" \
  --dataset.num_episodes=5 \
  --dataset.episode_time_s=30 \
  --dataset.reset_time_s=10 \
  --dataset.fps=30 \
  --dataset.push_to_hub=false \
  --dataset.video=true \
  --dataset.vcodec=h264 \
  --display_data=false
```

Successful two-camera test run:

- Time: 2026-06-16 04:37
- Dataset: `phl/piperx_single_cam_test_001`
- Local path: `/home/phl/.cache/huggingface/lerobot/phl/piperx_single_cam_test_001`
- Episodes saved: 1
- Frames saved: 365
- FPS: 30
- Videos:
  - `observation.images.top`: `420222072816`
  - `observation.images.wrist`: `347522071712`

If creating a fresh dataset and the directory already exists, LeRobot raises:

```text
FileExistsError: [Errno 17] File exists: '/home/phl/.cache/huggingface/lerobot/phl/piperx_single_cam_test_001'
```

Use `--resume=true` to append more episodes to the existing dataset. Only delete the folder when intentionally discarding the old run:

```bash
rm -rf /home/phl/.cache/huggingface/lerobot/phl/piperx_single_cam_test_001
```

For new recordings, use the workspace dataset location:

```text
/home/phl/workspace/dataset/Robot/piperx/piperx_single_cam_test_001
```

Recording keys:

- Right Arrow: end current episode early
- Left Arrow: re-record current episode
- Esc: stop recording

Inspect the dataset:

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_dataset_report \
  --dataset phl/piperx_single_test_001
```

## Replay

Replay episode 0:

```bash
cd /home/phl/workspace/fmc3-robotlab

PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_replay \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --dataset.repo_id=phl/piperx_single_test_001 \
  --dataset.episode=0
```

Replay episode 1:

```bash
cd /home/phl/workspace/fmc3-robotlab

PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_replay \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --dataset.repo_id=phl/piperx_single_test_001 \
  --dataset.episode=1
```

Replay episode 2:

```bash
cd /home/phl/workspace/fmc3-robotlab

PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_replay \
  --robot.type=piperx_follower \
  --robot.port=can_follower \
  --robot.id=my_piperx_follower \
  --robot.require_calibration=false \
  --robot.speed_ratio=20 \
  --dataset.repo_id=phl/piperx_single_test_001 \
  --dataset.episode=2
```
