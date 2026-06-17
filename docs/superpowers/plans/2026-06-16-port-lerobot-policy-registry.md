# Port LeRobot Policy Registry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Evo-RL register and load every policy name available in `/home/phl/workspace/lerobot` while preserving Evo-RL-only RL/HIL policies.

**Architecture:** Merge missing policy directories and the minimal shared support they require into Evo-RL. Keep Evo-RL's existing `sac`, `sarm`, `evo1`, `reward_classifier`, value, and HIL behavior intact. Verify through registry-level smoke tests using the Evo-RL conda environment.

**Tech Stack:** Python 3.10, LeRobot/Evo-RL policy factory, `PreTrainedConfig`, pytest.

---

### Task 1: Registry Smoke Test

**Files:**
- Create: `tests/policies/test_policy_registry_port.py`

- [ ] **Step 1: Write failing test**

```python
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_policy_config


def test_evo_rl_and_lerobot_policy_names_are_registered():
    expected = {
        "act",
        "diffusion",
        "eo1",
        "evo1",
        "gaussian_actor",
        "groot",
        "molmoact2",
        "multi_task_dit",
        "pi0",
        "pi05",
        "pi0_fast",
        "reward_classifier",
        "sac",
        "sarm",
        "smolvla",
        "tdmpc",
        "vla_jepa",
        "vqbet",
        "wall_x",
        "xvla",
    }
    assert expected.issubset(set(PreTrainedConfig.get_known_choices()))


def test_lerobot_ported_policy_configs_and_classes_resolve():
    for policy_type in ["eo1", "gaussian_actor", "molmoact2", "multi_task_dit", "vla_jepa"]:
        cfg = make_policy_config(policy_type)
        assert cfg.type == policy_type
        policy_cls = get_policy_class(policy_type)
        assert policy_cls.__name__.endswith("Policy")
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m pytest tests/policies/test_policy_registry_port.py -q
```

Expected: fail because the new policy names are missing from Evo-RL.

### Task 2: Port Missing Policy Modules

**Files:**
- Copy into `src/lerobot/policies/`: `eo1`, `gaussian_actor`, `molmoact2`, `multi_task_dit`, `vla_jepa`
- Modify: `src/lerobot/policies/factory.py`
- Modify: `src/lerobot/utils/import_utils.py`
- Modify: `src/lerobot/processor/__init__.py`
- Create if absent: `src/lerobot/types.py`
- Create if absent: `src/lerobot/utils/feature_utils.py`
- Create if absent: `src/lerobot/processor/relative_action_processor.py`
- Create if absent: `src/lerobot/processor/newline_task_processor.py`
- Create if absent: `src/lerobot/processor/render_messages_processor.py`

- [ ] **Step 1: Copy missing policy directories**

Use file copy from `/home/phl/workspace/lerobot/src/lerobot/policies/<name>` into Evo-RL.

- [ ] **Step 2: Merge factory imports and branches**

Add `EO1Config`, `GaussianActorConfig`, `MolmoAct2Config`, `MultiTaskDiTConfig`, and `VLAJEPAConfig`; add `get_policy_class`, `make_policy_config`, and `make_pre_post_processors` branches. Preserve existing Evo-RL branches for `Evo1Config`, `SACConfig`, `RewardClassifierConfig`, and `SARMConfig`.

- [ ] **Step 3: Add shared support files and exports**

Port only the processor/type/helper files needed by the new policies. Merge `processor/__init__.py` exports without removing Evo-RL exports.

- [ ] **Step 4: Run registry test**

Run:

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m pytest tests/policies/test_policy_registry_port.py -q
```

Expected: pass.

### Task 3: CLI and Regression Verification

**Files:**
- Test: `tests/policies/test_policy_registry_port.py`

- [ ] **Step 1: Verify train CLI choices include new names**

Run:

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m lerobot.scripts.lerobot_train --help
```

Expected: help output includes `eo1`, `gaussian_actor`, `molmoact2`, `multi_task_dit`, and `vla_jepa`.

- [ ] **Step 2: Verify existing PiperX registration still works**

Run:

```bash
PYTHONPATH=src /home/phl/miniconda3/envs/lerobot/bin/python -m pytest tests/test_piper_teleop.py tests/policies/test_policy_registry_port.py -q
```

Expected: pass.

- [ ] **Step 3: Check diff hygiene**

Run:

```bash
git diff --check
```

Expected: no whitespace errors.
