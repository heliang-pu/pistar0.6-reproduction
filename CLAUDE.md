# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

FMC3-RobotLab is a real-world **offline RL pipeline for vision-language-action (VLA) policies**, built as a fork/extension of [LeRobot](https://github.com/huggingface/lerobot) (pinned at version 0.4.4). The package is still named `lerobot` and lives under `src/lerobot/`, so most of the tree is upstream LeRobot. The FMC3-RobotLab value-add is layered on top: a value-function training/inference stage, an **Advantage-Conditioned Policy (ACP)** mechanism, and a human-in-the-loop recorder. When working here, assume upstream LeRobot conventions apply unless a file is one of the FMC3-RobotLab-specific additions listed below.

Supported real hardware: SO-series (SO100/SO101) over serial, and AgileX PiPER/PiPER-X over CAN (single and bimanual).

## Setup & common commands

```bash
conda create -y -n evo-rl python=3.10 && conda activate evo-rl
pip install -e .                 # core; add extras like pip install -e ".[smolvla]" or ".[all]"
```

Quality / tests (run from repo root):

```bash
pre-commit install                       # ruff-format, ruff, typos, pyupgrade, bandit, mypy, gitleaks, prettier
pre-commit run --all-files               # run all checks manually
git lfs install && git lfs pull          # needed before tests — pulls test artifacts under tests/artifacts/
pytest -sv ./tests                       # full suite (needs extras installed)
pytest -sv tests/value/test_pistar06_algorithms.py            # single file
pytest -sv tests/value/test_pistar06_algorithms.py::test_name # single test
make test-end-to-end DEVICE=cpu          # smoke-train+eval ACT/diffusion/tdmpc/smolvla on tiny configs
```

Lint config lives in `pyproject.toml`: ruff line-length 110, double quotes, `E501`/`T201` ignored. mypy is enabled only for select modules (`envs`, `configs`, `optim`, `model`, `cameras`, `motors`, `transport`); `lerobot.*` is otherwise `ignore_errors`.

All user-facing functionality is exposed as `lerobot-*` console scripts (entry points in `[project.scripts]` of `pyproject.toml` → `src/lerobot/scripts/lerobot_*.py`). CLIs use **draccus** for dataclass-based config parsing: every flag like `--acp.indicator_field=...` maps to a nested dataclass field, and `--config_path=<train_config.json>` reloads a saved run config.

## The FMC3-RobotLab iterative loop (the core architecture)

The whole pipeline is a closed loop. Understanding the data flow between stages matters more than any single file:

1. **Collect** (`lerobot-human-inloop-record`) → records a LeRobot dataset with extra `complementary_info.*` columns and per-episode `episode_success`.
2. **Value train** (`lerobot-value-train`) → trains a value function (currently only Pi*0.6 / `--value.type=pistar06`) on that dataset.
3. **Value infer** (`lerobot-value-infer`) → runs the value model over the dataset and **writes new columns back into the same dataset**: `complementary_info.value_<TAG>`, `advantage_<TAG>`, `acp_indicator_<TAG>`.
4. **Policy train** (`lerobot-train` with `--acp.enable=true`) → trains an advantage-conditioned VLA policy using the binary indicator column.
5. **Rollout** (`lerobot-human-inloop-record` again, with `--policy.path=...`) → deploy policy, collect next round, merge, repeat.

> Copy-pasteable, source-verified command walkthrough of this exact loop on AgileX PiPER-X single-arm leader-follower hardware: [docs/pistar06_piperx_single_arm_pipeline.md](docs/pistar06_piperx_single_arm_pipeline.md).

### ACP (Advantage-Conditioned Policy) — the key mechanism

ACP conditions the policy by **injecting a tag into the task text** (not via a separate model input). This is why the README states the policy "must support text/task input."

- Tags are defined in [src/lerobot/rl/acp_tags.py](src/lerobot/rl/acp_tags.py): `build_acp_tagged_task()` appends `\nAdvantage: positive` or `\nAdvantage: negative` to the task string. The **same** function is used at value-inference labeling time and at policy-training time, so they must stay in sync.
- During policy training, [src/lerobot/rl/acp_hook.py](src/lerobot/rl/acp_hook.py) (`ACPPromptHook`) is a raw-batch hook called in [lerobot_train.py](src/lerobot/scripts/lerobot_train.py) (`build_acp_raw_batch_hook` → applied per-step around line 442). It reads the binary `indicator_field`, rewrites `batch["task"]`, and applies `indicator_dropout_prob` (randomly leaves some tasks untagged so the policy learns both tagged and untagged behavior).
- The indicator column **must be strictly binary 0/1** — `acp_hook.py` raises on bool, float, non-1D, or non-{0,1} tensors. `compute_acp_indicator_stats` ([src/lerobot/rl/acp_dataset_stats.py](src/lerobot/rl/acp_dataset_stats.py)) logs the positive ratio at train start.
- ACP config dataclasses: training side is `ACPConfig` in [src/lerobot/configs/train.py](src/lerobot/configs/train.py); inference side is `ValueInferenceACPConfig` in [src/lerobot/configs/value.py](src/lerobot/configs/value.py) (`n_step` advantage horizon, `positive_ratio` for top-K binarization per task, `force_intervention_positive`).

### Value functions

Value implementations live under `src/lerobot/values/<name>/` and mirror the policy plugin layout: `configuration_*.py` (registered via `@PreTrainedConfig.register_subclass("<name>")`), `modeling_*.py` (a `PreTrainedPolicy` subclass implementing `forward`, `predict_value`, and `build_training_raw_batch_hook`), and `processor_*.py` (`make_<name>_pre_post_processors`). Only `pistar06` exists today, and `--value.type` is hard-checked against `"pistar06"` in [configs/value_train.py](src/lerobot/configs/value_train.py) and [scripts/lerobot_value_infer.py](src/lerobot/scripts/lerobot_value_infer.py) — adding a new value type requires relaxing those checks.

### FMC3-RobotLab-specific policies & the policy registry

Beyond the upstream LeRobot policy set, this repo adds its own policies under `src/lerobot/policies/`, all discovered through `policies/factory.py` via the same `@PreTrainedConfig.register_subclass("<name>")` decorator:

- **`evo1`** ([src/lerobot/policies/evo1/](src/lerobot/policies/evo1/)) — FMC3-RobotLab's own VLA: an InternVL3 embedder (`internvl3_embedder.py`) + flow-matching action head (`flow_matching.py`), `EVO1Policy` in `modeling_evo1.py`. Two-stage training via `--policy.training_stage`: `stage1` freezes the VLM and trains only the action head; `stage2` finetunes both. `resume_pretrain=true` is the stage1→stage2 handoff (load weights only, fresh optimizer/scheduler). Needs `flash-attn` matched exactly to your torch/CUDA/Python/ABI — see [evo1/README.md](src/lerobot/policies/evo1/README.md) and `evo1/KNOWN_ISSUES.md` before training.
- **RL-side policies** `sac`, `sarm`, and the reward classifier under `sac/reward_model/` (registered `reward_classifier`) back the HIL-SERL infra in `rl/`.

The `feature/port-lerobot-policies` branch is widening the factory to register **every** upstream LeRobot policy name (`eo1`, `groot`, `molmoact2`, `multi_task_dit`, `vla_jepa`, `wall_x`, `xvla`, ...) while keeping the FMC3-RobotLab-only policies intact; the contract is pinned by [tests/policies/test_policy_registry_port.py](tests/policies/test_policy_registry_port.py) (asserts the expected set is a subset of `PreTrainedConfig.get_known_choices()`). Add new policy names to that test when porting more.

### Human-in-the-loop recording

[lerobot_human_inloop_record.py](src/lerobot/scripts/lerobot_human_inloop_record.py) wraps recording with an intervention state machine (teleop can take over from the policy via the `i` hotkey). It auto-enables collector-id tracking and writes these extra columns vs. plain `lerobot-record`:
- `complementary_info.policy_action`, `complementary_info.is_intervention`, `complementary_info.state`, `complementary_info.collector_policy_id` (`human` or a policy id), and per-episode `episode_success`.
Hotkeys: `i` intervention toggle, `s` success+end, `f` failure+end, `→` end loop early, `←` re-record episode, `Esc` stop session.

## Code layout

- `src/lerobot/` — the installed package (named `lerobot`). Upstream subsystems: `policies/`, `datasets/`, `robots/`, `teleoperators/`, `cameras/`, `motors/`, `processor/`, `optim/`, `envs/`, `transport/`, `async_inference/`. FMC3-RobotLab-only policies live in `policies/` too: `evo1/`, `sac/`, `sarm/` (see "FMC3-RobotLab-specific policies" above).
- `src/lerobot/values/` — **FMC3-RobotLab**: value function plugins.
- `src/lerobot/rl/` — **FMC3-RobotLab** ACP code (`acp_hook.py`, `acp_tags.py`, `acp_dataset_stats.py`) plus upstream HIL-SERL actor/learner RL infra (`actor.py`, `learner.py`, `buffer.py`, `gym_manipulator.py`, ...).
- `src/lerobot/scripts/` — all CLI entry points. FMC3-RobotLab-specific: `lerobot_human_inloop_record.py`, `lerobot_value_train.py`, `lerobot_value_infer.py`, `lerobot_dataset_report.py`, `lerobot_export_boundary_frames.py`.
- `src/lerobot/configs/` — draccus config dataclasses. FMC3-RobotLab-specific: `value.py`, `value_train.py`; ACP additions in `train.py`.
- `tests/` — mirrors the source layout (`tests/value/`, `tests/rl/`, `tests/policies/`, ...). Use the matching subdir when adding tests.
- `src/lerobot/assets/piper_description/` and `piper_x_description/` are **Git LFS** assets — run `git lfs pull` / `git lfs checkout` for them before PiPER teleop.

## Conventions

- New policies/values/robots are registered via decorators and discovered through a factory (e.g. `policies/factory.py`); follow the existing `configuration_*` / `modeling_*` / `processor_*` triplet layout rather than inventing a new structure.
- Don't work on `main`; branch off, run `pre-commit` and tests, rebase before PR (see [CONTRIBUTING.md](CONTRIBUTING.md)).
- Many training flows support multi-GPU via `accelerate launch --multi_gpu --num_processes=N $(which lerobot-train) ...`; logging backends include both `--wandb.enable=true` and a swanlab backend.
