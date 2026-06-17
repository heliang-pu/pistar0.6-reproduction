# FMC3-RobotLab Rename Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the human-facing project identity from `Evo-RL` to `FMC3-RobotLab` while keeping LeRobot-compatible package paths, robot names, dataset schemas, and CLI commands unchanged.

**Architecture:** This is a conservative branding rename. Root README files and static website copy become FMC3-facing, while `src/lerobot`, `lerobot-*` entry points, policy names, and robot config names stay untouched so existing PiperX teleoperation, recording, replay, and training flows continue to work.

**Tech Stack:** Markdown, static HTML/CSS/JS website assets, Python packaging metadata verification, shell-based text search, existing LeRobot CLI entry points.

---

## File Structure

- Modify `README.md`: English project title, badges, focus section, installation snippet, community/project links, affiliation text, citation, and compatibility note.
- Modify `README.zh-CN.md`: Chinese equivalents of the English README changes.
- Modify `website/index.html`: static website metadata, visible project name, GitHub link, citation, footer, and alt text.
- Modify `website/app.js`: English/Chinese website copy rendered from JavaScript and localStorage key names.
- Modify `website/README.md`: static website folder description and preference key documentation.
- Do not modify `pyproject.toml` in this rename pass because it already contains unrelated uncommitted policy registry changes. Verify that `pyproject.toml` still keeps `name = "lerobot"` and the existing `lerobot-*` CLI entry points.

Use the currently configured FMC3 remote as the repository link:

```text
git@github.com:Fmc3-Robotics-Devs/fmc3-piperx-pistar6.git
https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6
```

## Task 1: Update English README Branding

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Inspect current English README references**

Run:

```bash
rg -n "Evo-RL|MINT-SJTU|Evo-Tech|evorl|SJTU|EvoMind|business@evomind-tech.com" README.md
```

Expected: matches in the title, badge links, focus heading, install snippet, community section, affiliation block, citation, and star history.

- [ ] **Step 2: Replace the English project header and focus text**

Use `apply_patch` to change the top of `README.md` to use this exact identity:

```markdown
<h1 align="center">FMC3-RobotLab</h1>

<p align="center">
  <a href="https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6"><img alt="FMC3 repository" src="https://img.shields.io/badge/FMC3-Repository-0ea5e9"/></a>
  <a href="https://github.com/huggingface/lerobot"><img alt="lerobot version" src="https://img.shields.io/badge/LeRobot-0.4.4-f59e0b"/></a>
  <a href="#model--dataset"><img alt="hugging face model coming soon" src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Model&message=Coming%20Soon&color=9ca3af"/></a>
  <a href="#model--dataset"><img alt="hugging face dataset coming soon" src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Dataset&message=Coming%20Soon&color=9ca3af"/></a>
  <a href="./LICENSE"><img alt="license" src="https://img.shields.io/badge/License-Apache--2.0-ef4444"/></a>
</p>

<p align="center"><strong>FMC3 Robotics</strong></p>
```

Then replace the first focus heading and bullets with:

```markdown
## 🎯 FMC3-RobotLab Focus

- **FMC3 internal robot learning stack**: we maintain one practical codebase for teleoperation, data collection, replay, imitation learning, human-in-the-loop collection, and real-world RL.
- **PiperX-first hardware workflows**: we support AgileX/松灵 PiPER and PiPER-X single-arm and dual-arm workflows with CAN-based leader/follower operation.
- **LeRobot-compatible foundation**: we keep LeRobot-compatible commands, datasets, policies, and robot registration names so internal experiments can reuse upstream tooling.
```

- [ ] **Step 3: Update the English installation snippet**

Replace the installation command block with:

```bash
git clone git@github.com:Fmc3-Robotics-Devs/fmc3-piperx-pistar6.git FMC3-RobotLab
cd FMC3-RobotLab
conda create -y -n fmc3-robotlab python=3.10
conda activate fmc3-robotlab
pip install -e .
```

Immediately after the `pip install -e .` block, add this compatibility note:

```markdown
> Compatibility note: the Python package and CLI entry points intentionally keep the `lerobot` / `lerobot-*` names. This preserves compatibility with LeRobot datasets, policy checkpoints, robot registrations, and existing FMC3 run scripts.
```

- [ ] **Step 4: Update English community, affiliation, citation, and footer sections**

Use these exact replacements:

````markdown
## Community Channels

- Documentation: [`docs/README.md`](./docs/README.md)
- GitHub Issues: [Create an issue](https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6/issues)
- Internal owner: FMC3 Robotics

## Affiliations

FMC3-RobotLab is maintained by FMC3 Robotics for internal robot learning research and deployment workflows.

## Citation

```bibtex
@misc{fmc3robotlab2026,
  title        = {FMC3-RobotLab: FMC3 Robotics Internal Robot Learning Stack},
  author       = {FMC3 Robotics},
  year         = {2026},
  howpublished = {\url{https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6}}
}
```

## License

Apache-2.0. See [LICENSE](./LICENSE).

## Upstream Acknowledgements

FMC3-RobotLab is built on LeRobot and Evo-RL. Upstream command names and package paths are retained where they are part of the working robotics interface.
````

Remove the old WeChat post link, EvoMind email, EvoMind/SJTU image block, and Star History section from `README.md`.

- [ ] **Step 5: Verify English README references**

Run:

```bash
rg -n "Evo-Tech|evorl.example.com|business@evomind-tech.com|MINT-SJTU/Evo-RL|Star History|EvoMind|SJTU" README.md
```

Expected: no matches.

Run:

```bash
rg -n "FMC3-RobotLab|FMC3 Robotics|lerobot-teleoperate|piperx_follower" README.md
```

Expected: matches for the new project name and existing LeRobot/PiperX workflow commands.

## Task 2: Update Chinese README Branding

**Files:**
- Modify: `README.zh-CN.md`

- [ ] **Step 1: Inspect current Chinese README references**

Run:

```bash
rg -n "Evo-RL|MINT-SJTU|Evo-Tech|evorl|SJTU|EvoMind|business@evomind-tech.com" README.zh-CN.md
```

Expected: matches in the title, badge links, focus heading, install snippet, community section, affiliation block, citation, and star history.

- [ ] **Step 2: Replace the Chinese project header and focus text**

Use `apply_patch` to change the top of `README.zh-CN.md` to use this exact identity:

```markdown
<h1 align="center">FMC3-RobotLab</h1>

<p align="center">
  <a href="https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6"><img alt="FMC3 repository" src="https://img.shields.io/badge/FMC3-Repository-0ea5e9"/></a>
  <a href="https://github.com/huggingface/lerobot"><img alt="lerobot version" src="https://img.shields.io/badge/LeRobot-0.4.4-f59e0b"/></a>
  <a href="#model--dataset"><img alt="hugging face model coming soon" src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Model&message=Coming%20Soon&color=9ca3af"/></a>
  <a href="#model--dataset"><img alt="hugging face dataset coming soon" src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Dataset&message=Coming%20Soon&color=9ca3af"/></a>
  <a href="./LICENSE"><img alt="license" src="https://img.shields.io/badge/License-Apache--2.0-ef4444"/></a>
</p>

<p align="center"><strong>FMC3 Robotics</strong></p>
```

Then replace the first focus heading and bullets with:

```markdown
## 🎯 FMC3-RobotLab 关注点

- **FMC3 内部机器人学习栈**：维护一套覆盖摇操、数据采集、replay、模仿学习、人类介入采集和真实机器人 RL 的实用代码库。
- **PiperX 优先的硬件流程**：支持 AgileX/松灵 PiPER 与 PiPER-X 的单臂、双臂 CAN 主从臂工作流。
- **保持 LeRobot 兼容**：保留 LeRobot 兼容的命令、数据集、策略和机器人注册名，方便内部实验复用上游工具链。
```

- [ ] **Step 3: Update the Chinese installation snippet**

Replace the installation command block with:

```bash
git clone git@github.com:Fmc3-Robotics-Devs/fmc3-piperx-pistar6.git FMC3-RobotLab
cd FMC3-RobotLab
conda create -y -n fmc3-robotlab python=3.10
conda activate fmc3-robotlab
pip install -e .
```

Immediately after the `pip install -e .` block, add this compatibility note:

```markdown
> 兼容性说明：Python 包名和 CLI 入口会继续保留 `lerobot` / `lerobot-*`。这样可以保持 LeRobot 数据集、策略 checkpoint、机器人注册名和 FMC3 现有运行脚本的兼容性。
```

- [ ] **Step 4: Update Chinese community, affiliation, citation, and footer sections**

Use these exact replacements:

````markdown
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
````

Remove the old WeChat post link, EvoMind email, EvoMind/SJTU image block, and Star History section from `README.zh-CN.md`.

- [ ] **Step 5: Verify Chinese README references**

Run:

```bash
rg -n "Evo-Tech|evorl.example.com|business@evomind-tech.com|MINT-SJTU/Evo-RL|Star 历史|EvoMind|SJTU" README.zh-CN.md
```

Expected: no matches.

Run:

```bash
rg -n "FMC3-RobotLab|FMC3 Robotics|lerobot-teleoperate|piperx_follower" README.zh-CN.md
```

Expected: matches for the new project name and existing LeRobot/PiperX workflow commands.

## Task 3: Update Static Website Copy

**Files:**
- Modify: `website/index.html`
- Modify: `website/app.js`
- Modify: `website/README.md`

- [ ] **Step 1: Inspect current website branding references**

Run:

```bash
rg -n "Evo-RL|MINT-SJTU|Evo-Tech|evorl|SJTU|EvoMind|business@evomind-tech.com" website
```

Expected: matches in `website/index.html`, `website/app.js`, and `website/README.md`.

- [ ] **Step 2: Update `website/index.html` static text**

Use `apply_patch` to make these exact replacements in `website/index.html`:

```text
Evo-RL | Continuous Open-Source Real-World RL
FMC3-RobotLab | FMC3 Robotics Internal Robot Learning Stack

Evo-RL: continuous open-source real-world reinforcement learning on SO101 and AgileX PiPER, with a full reproducible CLI pipeline.
FMC3-RobotLab: FMC3 Robotics' internal robot learning stack for PiperX teleoperation, data collection, replay, imitation learning, human-in-the-loop collection, and real-world RL.

Evo-RL
FMC3-RobotLab

https://github.com/MINT-SJTU/Evo-RL
https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6

SJTU community visual
FMC3 Robotics

EvoMind
FMC3 Robotics

Evo-RL signals chart
FMC3-RobotLab signals chart

Evo-RL reuses LeRobot's practical data and inference stack while adding value-guided
FMC3-RobotLab keeps LeRobot's practical data and inference stack while adding FMC3 PiperX workflows and value-guided

Scan to join EvoMind's WeChat community and follow project updates.
FMC3 Robotics internal project updates are maintained in the company repository.

business@evomind-tech.com
FMC3 Robotics

@misc{evorl2026,
@misc{fmc3robotlab2026,

title        = {Evo-RL: Continuous Open-Source Real-World RL on SO101 and Beyond},
title        = {FMC3-RobotLab: FMC3 Robotics Internal Robot Learning Stack},

author       = {Evo-RL Contributors},
author       = {FMC3 Robotics},

howpublished = {\url{https://github.com/MINT-SJTU/Evo-RL}}
howpublished = {\url{https://github.com/Fmc3-Robotics-Devs/fmc3-piperx-pistar6}}

Evo-RL • Apache-2.0 •
FMC3-RobotLab • Apache-2.0 •
```

- [ ] **Step 3: Update `website/app.js` rendered English and Chinese copy**

Use `apply_patch` to make these exact replacements in `website/app.js`:

```text
const STORAGE_LANG_KEY = "evorl_lang";
const STORAGE_LANG_KEY = "fmc3_robotlab_lang";

const STORAGE_THEME_KEY = "evorl_theme";
const STORAGE_THEME_KEY = "fmc3_robotlab_theme";

Evo-RL | Continuous Open-Source Real-World RL
FMC3-RobotLab | FMC3 Robotics Internal Robot Learning Stack

Evo-RL: continuous open-source real-world reinforcement learning on SO101 and AgileX PiPER, with a full reproducible CLI pipeline and offline value/policy training.
FMC3-RobotLab: FMC3 Robotics' internal robot learning stack for PiperX teleoperation, data collection, replay, imitation learning, human-in-the-loop collection, and real-world RL.

Evo-RL reuses LeRobot's practical data and inference stack while adding value-guided filtering signals
FMC3-RobotLab keeps LeRobot's practical data and inference stack while adding FMC3 PiperX workflows and value-guided filtering signals

Scan to join EvoMind's WeChat community and follow project updates.
FMC3 Robotics internal project updates are maintained in the company repository.

Evo-RL | 持续开源真实世界强化学习
FMC3-RobotLab | FMC3 Robotics 内部机器人学习平台

Evo-RL：面向 SO101 与 AgileX PiPER 的真实世界强化学习开源项目，提供可复现的全流程命令行管线，并包含离线 value/policy 训练。
FMC3-RobotLab：FMC3 Robotics 内部机器人学习平台，面向 PiperX 摇操、数据采集、replay、模仿学习、人类介入采集和真实机器人 RL 流程。

Evo-RL 复用了 LeRobot 的实用数据与推理栈
FMC3-RobotLab 保留了 LeRobot 的实用数据与推理栈

扫码加入 EvoMind 微信社区，获取 Evo-RL 的最新项目动态。
FMC3 Robotics 内部项目动态由公司私有仓库维护。
```

- [ ] **Step 4: Update `website/README.md`**

Replace the whole file with:

````markdown
# FMC3-RobotLab Project Website

This folder contains the static project webpage for FMC3-RobotLab.

## Files

- `index.html`: page structure and content
- `styles.css`: visual system and responsive layout
- `app.js`: chart rendering, reveal animation, interaction, language/theme switching
- `assets/images`: shared static images used by website and root README
- `assets/gifs`: shared GIF gallery used by website and root README
- `assets/videos`: local mp4 files used when a website preview needs video media

## Local Preview

From repo root:

```bash
cd website
python -m http.server 8000
```

Open `http://localhost:8000`.

## UI Controls

- Language switch: `EN` / `中` in the top-right corner
- Theme switch: `Day` / `Night` in the top-right corner
- Preferences persist via `localStorage` (`fmc3_robotlab_lang`, `fmc3_robotlab_theme`)

## Replace Visual Media

The website and root README share media under `assets/`:

- `assets/images/*`
- `assets/gifs/*`

## Replace Curve Data

Edit `metrics` in `app.js`:

- `value.points`
- `advantage.points`
- `success.points`

Each array corresponds to rounds `R1 ... R8` in the chart.
````

- [ ] **Step 5: Verify website references**

Run:

```bash
rg -n "MINT-SJTU/Evo-RL|Evo-Tech|evorl_lang|evorl_theme|business@evomind-tech.com|EvoMind|SJTU community visual" website
```

Expected: no matches.

Run:

```bash
rg -n "FMC3-RobotLab|FMC3 Robotics|fmc3_robotlab_lang|fmc3_robotlab_theme" website
```

Expected: matches in `website/index.html`, `website/app.js`, and `website/README.md`.

## Task 4: Validate Compatibility and Commit Rename

**Files:**
- Verify: `pyproject.toml`
- Verify: `README.md`
- Verify: `README.zh-CN.md`
- Verify: `website/index.html`
- Verify: `website/app.js`
- Verify: `website/README.md`
- Commit: all files modified by this plan plus `docs/superpowers/plans/2026-06-16-fmc3-robotlab-rename.md`

- [ ] **Step 1: Verify Python package and CLI names stayed compatible**

Run:

```bash
rg -n '^name = "lerobot"|lerobot-teleoperate|lerobot-record|lerobot-replay|lerobot-train|lerobot-human-inloop-record' pyproject.toml
```

Expected: `name = "lerobot"` is still present, and the existing `lerobot-*` CLI entry points are still present.

- [ ] **Step 2: Verify old project identity is removed from active public-facing docs**

Run:

```bash
rg -n "MINT-SJTU/Evo-RL|Evo-Tech|evorl.example.com|business@evomind-tech.com|Star History|Star 历史|EvoMind|SJTU community visual" README.md README.zh-CN.md website
```

Expected: no matches.

- [ ] **Step 3: Verify intentional upstream attribution remains**

Run:

```bash
rg -n "Evo-RL|LeRobot|FMC3-RobotLab|FMC3 Robotics" README.md README.zh-CN.md website docs/superpowers/specs/2026-06-16-fmc3-robotlab-rename-design.md
```

Expected: `FMC3-RobotLab` and `FMC3 Robotics` appear throughout the renamed docs; `Evo-RL` appears only in upstream acknowledgement or design/spec context; `LeRobot` still appears in compatibility notes and setup docs.

- [ ] **Step 4: Verify help text still exposes PiperX registrations**

Run:

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_teleoperate --help | rg "piperx_follower|piperx_leader|bi_piperx_follower|bi_piperx_leader"
```

Expected: all four PiperX robot/teleop registration names are listed.

- [ ] **Step 5: Check diff cleanliness**

Run:

```bash
git diff --check README.md README.zh-CN.md website/index.html website/app.js website/README.md docs/superpowers/plans/2026-06-16-fmc3-robotlab-rename.md
```

Expected: no whitespace errors.

- [ ] **Step 6: Review final rename diff**

Run:

```bash
git diff -- README.md README.zh-CN.md website/index.html website/app.js website/README.md docs/superpowers/plans/2026-06-16-fmc3-robotlab-rename.md
```

Expected: only branding, project copy, link, and citation changes from this plan.

- [ ] **Step 7: Commit only rename files**

Run:

```bash
git add README.md README.zh-CN.md website/index.html website/app.js website/README.md docs/superpowers/plans/2026-06-16-fmc3-robotlab-rename.md
git commit -m "Rename project branding to FMC3-RobotLab"
```

Expected: a new commit containing only the rename plan and branding/docs changes. Existing unrelated policy registry work remains unstaged if it was unstaged before this task.
