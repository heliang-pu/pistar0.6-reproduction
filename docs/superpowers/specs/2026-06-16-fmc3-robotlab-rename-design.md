# FMC3-RobotLab Rename Design

## Context

This repository is currently branded as `Evo-RL`, while the working codebase is a company-internal robotics stack for FMC3 Robotics. It keeps LeRobot-compatible package paths, commands, datasets, robot registrations, and policy loading, while adding FMC3-specific PiperX teleoperation, recording, replay, policy support, and RL workflows.

The new project name is `FMC3-RobotLab`.

## Goal

Rename the project-facing identity from `Evo-RL` to `FMC3-RobotLab` without breaking working robotics workflows.

The renamed project should read as FMC3 Robotics' internal robot learning platform for:

- teleoperation
- data collection
- replay
- policy training and inference
- human-in-the-loop and RL workflows
- PiperX single-arm and dual-arm support

## Scope

Update human-facing project branding:

- README titles and descriptions
- Chinese README titles and descriptions
- clone/setup snippets that mention the old repository path
- project links and issue/source references where appropriate
- citation or acknowledgement text that still identifies the project as `Evo-RL`
- local run documentation if it presents `Evo-RL` as the active project name

Keep LeRobot compatibility intact:

- keep the Python package path as `src/lerobot`
- keep CLI entry points such as `lerobot-teleoperate`, `lerobot-record`, `lerobot-replay`, and `lerobot-train`
- keep config names, robot type names, policy type names, and dataset field names unchanged
- keep existing dataset compatibility with LeRobot v3

## Non-Goals

This rename will not:

- rename the Python package from `lerobot` to `fmc3_robotlab`
- rename existing CLI commands
- change dataset schemas
- change robot registration names such as `piperx_follower` or `bi_piperx_follower`
- change training, teleoperation, replay, or RL behavior
- migrate historical dataset paths automatically

## Recommended Identity Text

Use this short English description:

`FMC3-RobotLab is FMC3 Robotics' internal robot learning stack built on LeRobot and Evo-RL, with first-class support for PiperX teleoperation, data collection, replay, imitation learning, human-in-the-loop collection, and real-world RL workflows.`

Use this short Chinese description:

`FMC3-RobotLab 是 FMC3 Robotics 内部使用的机器人学习平台，基于 LeRobot 与 Evo-RL，面向 PiperX 摇操、数据采集、replay、模仿学习、人类介入采集和真实机器人 RL 流程。`

## Implementation Approach

Use a conservative branding rename.

1. Update top-level README files first.
2. Update project metadata links only where they describe this repository's identity.
3. Do not alter import paths, package names, CLI entry points, robot names, or policy names.
4. Add a short compatibility note explaining why commands still use the `lerobot-*` prefix.

## Validation

After the rename:

- run a text search to verify old `Evo-RL` references are either removed or intentionally preserved as upstream attribution
- verify `pyproject.toml` still exposes the same `lerobot-*` entry points
- verify `lerobot_teleoperate --help` still lists PiperX robot and teleop types
- optionally run the existing policy registry smoke test if policy metadata was touched

## Open Decision

The final GitHub remote URL is not decided in this spec. If the repository will be pushed to a new FMC3 Robotics remote, update clone/source/issue links to that URL during implementation.
