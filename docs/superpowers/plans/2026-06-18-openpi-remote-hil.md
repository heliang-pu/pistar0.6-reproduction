# OpenPI Remote HIL Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an `openpi_remote` LeRobot policy adapter so `lerobot-human-inloop-record` can drive PiPER-X from an already running OpenPI JAX websocket policy server while preserving existing human-in-loop recording fields and controls.

**Architecture:** Implement `openpi_remote` as a normal policy registry entry with no local JAX dependency. The policy lazily imports `openpi_client.websocket_client_policy.WebsocketClientPolicy`, converts LeRobot tensor batches to OpenPI websocket dictionaries, caches returned action chunks, and lets existing `record_loop()` handle intervention, policy action storage, and collector provenance.

**Tech Stack:** Python 3.10, PyTorch tensors for LeRobot policy interface, OpenPI websocket client at `/home/phl/workspace/openpi/packages/openpi-client/src`, pytest, existing LeRobot `PreTrainedConfig`, `PreTrainedPolicy`, and `PolicyProcessorPipeline`.

---

### File Structure

- Create `src/lerobot/policies/openpi_remote/__init__.py`: exports config, policy, and processor factory.
- Create `src/lerobot/policies/openpi_remote/configuration_openpi_remote.py`: config dataclass and feature validation.
- Create `src/lerobot/policies/openpi_remote/modeling_openpi_remote.py`: websocket policy adapter.
- Create `src/lerobot/policies/openpi_remote/processor_openpi_remote.py`: identity pre/post processors.
- Modify `src/lerobot/policies/factory.py`: register the config class with static imports and dispatch policy/config/processor factories.
- Modify `src/lerobot/scripts/lerobot_record.py`: reject ACP inference for `openpi_remote` before robot connection.
- Modify `tests/policies/test_policy_registry_port.py`: include `openpi_remote`.
- Create `tests/policies/openpi_remote/test_openpi_remote.py`: adapter unit tests with a fake websocket client.
- Modify `tests/test_control_robot.py`: ACP guard test for `RecordConfig`/`record()`.
- Modify `piper_x_runs/USAGE.md`: add OpenPI remote HIL usage notes.

---

### Task 1: Register `openpi_remote` Config And Factory Entry

**Files:**
- Create: `src/lerobot/policies/openpi_remote/__init__.py`
- Create: `src/lerobot/policies/openpi_remote/configuration_openpi_remote.py`
- Modify: `src/lerobot/policies/factory.py`
- Modify: `tests/policies/test_policy_registry_port.py`
- Test: `tests/policies/test_policy_registry_port.py`

- [ ] **Step 1: Write the failing registry test**

Edit `tests/policies/test_policy_registry_port.py`:

```python
EXPECTED_POLICY_NAMES = {
    "act",
    "diffusion",
    "eo1",
    "evo1",
    "gaussian_actor",
    "groot",
    "molmoact2",
    "multi_task_dit",
    "openpi_remote",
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
```

Add a focused assertion after the existing parametrized tests:

```python
def test_openpi_remote_policy_class_resolves_to_adapter():
    policy_cls = get_policy_class("openpi_remote")
    assert policy_cls.__name__ == "OpenPIRemotePolicy"
```

- [ ] **Step 2: Run registry test to verify it fails**

Run:

```bash
pytest -q tests/policies/test_policy_registry_port.py::test_evo_rl_and_lerobot_policy_names_are_registered tests/policies/test_policy_registry_port.py::test_openpi_remote_policy_class_resolves_to_adapter
```

Expected: FAIL because `openpi_remote` is not a registered config choice and `get_policy_class("openpi_remote")` cannot resolve.

- [ ] **Step 3: Add minimal config and package exports**

Create `src/lerobot/policies/openpi_remote/configuration_openpi_remote.py`:

```python
#!/usr/bin/env python

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE


@PreTrainedConfig.register_subclass("openpi_remote")
@dataclass
class OpenPIRemoteConfig(PreTrainedConfig):
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str | None = None

    action_dim: int = 7
    action_horizon: int = 10
    actions_per_chunk: int = 10

    state_key: str = OBS_STATE
    base_image_key: str = f"{OBS_IMAGES}.top"
    wrist_image_key: str = f"{OBS_IMAGES}.left_wrist"
    prompt_key: str = "prompt"

    enable_rtc: bool = False
    rtc_control_key: str = "openpi_rtc"
    rtc_fps: int = 30
    rtc_inference_delay: int | None = None
    rtc_execution_horizon: int = 10
    rtc_max_guidance_weight: float = 10.0
    rtc_prefix_attention_schedule: str = "EXP"
    connection_timeout_s: float = 10.0

    normalization_mapping: dict[str, NormalizationMode] | None = None

    def __post_init__(self):
        super().__post_init__()
        if not 1 <= self.port <= 65535:
            raise ValueError(f"`port` must be between 1 and 65535, got {self.port}.")
        for field_name in ("action_dim", "action_horizon", "actions_per_chunk", "rtc_fps", "rtc_execution_horizon"):
            value = getattr(self, field_name)
            if value <= 0:
                raise ValueError(f"`{field_name}` must be positive, got {value}.")
        if self.actions_per_chunk > self.action_horizon:
            raise ValueError("`actions_per_chunk` must be <= `action_horizon`.")
        schedule = self.rtc_prefix_attention_schedule.upper()
        if schedule not in {"ZEROS", "ONES", "LINEAR", "EXP"}:
            raise ValueError("`rtc_prefix_attention_schedule` must be one of ZEROS, ONES, LINEAR, EXP.")
        self.rtc_prefix_attention_schedule = schedule

    def validate_features(self) -> None:
        if self.input_features is None:
            self.input_features = {}
        if self.output_features is None:
            self.output_features = {}
        self.input_features.setdefault(
            self.state_key,
            PolicyFeature(type=FeatureType.STATE, shape=(self.action_dim,)),
        )
        self.input_features.setdefault(
            self.base_image_key,
            PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        )
        self.input_features.setdefault(
            self.wrist_image_key,
            PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        )
        self.output_features.setdefault(
            ACTION,
            PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,)),
        )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig()

    def get_scheduler_preset(self):
        return None

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.action_horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None
```

Create `src/lerobot/policies/openpi_remote/__init__.py`:

```python
from .configuration_openpi_remote import OpenPIRemoteConfig

__all__ = ["OpenPIRemoteConfig"]
```

- [ ] **Step 4: Add factory imports and class/config dispatch**

Modify `src/lerobot/policies/factory.py` imports near the other policy configs:

```python
from lerobot.policies.openpi_remote.configuration_openpi_remote import OpenPIRemoteConfig
```

Add to `get_policy_class()` before the `else` fallback:

```python
    elif name == "openpi_remote":
        from lerobot.policies.openpi_remote.modeling_openpi_remote import OpenPIRemotePolicy

        return OpenPIRemotePolicy
```

Add to `make_policy_config()` before `pi0`:

```python
    elif policy_type == "openpi_remote":
        return OpenPIRemoteConfig(**kwargs)
```

- [ ] **Step 5: Add a minimal policy stub so registry resolves**

Create `src/lerobot/policies/openpi_remote/modeling_openpi_remote.py`:

```python
#!/usr/bin/env python

import torch
from torch import Tensor

from lerobot.policies.openpi_remote.configuration_openpi_remote import OpenPIRemoteConfig
from lerobot.policies.pretrained import PreTrainedPolicy


class OpenPIRemotePolicy(PreTrainedPolicy):
    config_class = OpenPIRemoteConfig
    name = "openpi_remote"

    def __init__(self, config: OpenPIRemoteConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

    def get_optim_params(self) -> dict:
        return {}

    def reset(self):
        return None

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("openpi_remote is an inference-only policy.")

    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        raise NotImplementedError

    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        raise NotImplementedError
```

Update `src/lerobot/policies/openpi_remote/__init__.py`:

```python
from .configuration_openpi_remote import OpenPIRemoteConfig
from .modeling_openpi_remote import OpenPIRemotePolicy

__all__ = ["OpenPIRemoteConfig", "OpenPIRemotePolicy"]
```

- [ ] **Step 6: Run registry test to verify it passes**

Run:

```bash
pytest -q tests/policies/test_policy_registry_port.py::test_evo_rl_and_lerobot_policy_names_are_registered tests/policies/test_policy_registry_port.py::test_openpi_remote_policy_class_resolves_to_adapter
```

Expected: PASS.

- [ ] **Step 7: Commit Task 1**

```bash
git add src/lerobot/policies/factory.py src/lerobot/policies/openpi_remote tests/policies/test_policy_registry_port.py
git commit -m "feat: register OpenPI remote policy"
```

---

### Task 2: Implement OpenPI Remote Adapter Behavior

**Files:**
- Modify: `src/lerobot/policies/openpi_remote/modeling_openpi_remote.py`
- Create: `tests/policies/openpi_remote/test_openpi_remote.py`

- [ ] **Step 1: Write failing adapter behavior tests**

Create `tests/policies/openpi_remote/test_openpi_remote.py`:

```python
import numpy as np
import pytest
import torch

from lerobot.policies.openpi_remote import OpenPIRemoteConfig, OpenPIRemotePolicy


class FakeWebsocketClient:
    def __init__(self, host="0.0.0.0", port=None, api_key=None):
        self.host = host
        self.port = port
        self.api_key = api_key
        self.calls = []
        self.reset_calls = 0
        self.responses = [
            {"actions": np.array([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]], dtype=np.float32)}
        ]

    def infer(self, obs):
        self.calls.append(obs)
        return self.responses.pop(0)

    def reset(self):
        self.reset_calls += 1


def make_batch():
    return {
        "observation.state": torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]], dtype=torch.float32),
        "observation.images.top": torch.rand(1, 3, 4, 5, dtype=torch.float32),
        "observation.images.left_wrist": torch.rand(1, 3, 4, 5, dtype=torch.float32),
        "task": ["pick up the object"],
    }


def test_config_validation_rejects_invalid_values():
    with pytest.raises(ValueError, match="port"):
        OpenPIRemoteConfig(port=70000)
    with pytest.raises(ValueError, match="action_dim"):
        OpenPIRemoteConfig(action_dim=0)
    with pytest.raises(ValueError, match="actions_per_chunk"):
        OpenPIRemoteConfig(action_horizon=2, actions_per_chunk=3)
    with pytest.raises(ValueError, match="rtc_prefix_attention_schedule"):
        OpenPIRemoteConfig(rtc_prefix_attention_schedule="BAD")


def test_select_action_maps_batch_and_caches_returned_actions(monkeypatch):
    monkeypatch.setattr(
        "lerobot.policies.openpi_remote.modeling_openpi_remote.WebsocketClientPolicy",
        FakeWebsocketClient,
    )
    policy = OpenPIRemotePolicy(OpenPIRemoteConfig(actions_per_chunk=2, device="cpu"))

    first = policy.select_action(make_batch())
    second = policy.select_action(make_batch())

    torch.testing.assert_close(first, torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.float32))
    torch.testing.assert_close(second, torch.tensor([[8, 9, 10, 11, 12, 13, 14]], dtype=torch.float32))
    assert len(policy._client.calls) == 1
    sent = policy._client.calls[0]
    assert set(sent) == {
        "observation.state",
        "observation.images.top",
        "observation.images.left_wrist",
        "prompt",
    }
    assert sent["prompt"] == "pick up the object"
    assert sent["observation.state"].shape == (7,)
    assert sent["observation.images.top"].shape == (4, 5, 3)
    assert sent["observation.images.left_wrist"].shape == (4, 5, 3)


def test_predict_action_chunk_returns_batched_tensor(monkeypatch):
    monkeypatch.setattr(
        "lerobot.policies.openpi_remote.modeling_openpi_remote.WebsocketClientPolicy",
        FakeWebsocketClient,
    )
    policy = OpenPIRemotePolicy(OpenPIRemoteConfig(actions_per_chunk=2, device="cpu"))

    chunk = policy.predict_action_chunk(make_batch())

    assert chunk.shape == (1, 2, 7)
    torch.testing.assert_close(
        chunk,
        torch.tensor([[[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]]], dtype=torch.float32),
    )


def test_reset_clears_cache_and_resets_timestep(monkeypatch):
    monkeypatch.setattr(
        "lerobot.policies.openpi_remote.modeling_openpi_remote.WebsocketClientPolicy",
        FakeWebsocketClient,
    )
    policy = OpenPIRemotePolicy(OpenPIRemoteConfig(actions_per_chunk=2, device="cpu"))
    policy.select_action(make_batch())

    policy.reset()

    assert len(policy._action_queue) == 0
    assert policy._local_timestep == 0
    assert policy._client.reset_calls == 1


def test_rtc_metadata_is_sent_when_enabled(monkeypatch):
    monkeypatch.setattr(
        "lerobot.policies.openpi_remote.modeling_openpi_remote.WebsocketClientPolicy",
        FakeWebsocketClient,
    )
    policy = OpenPIRemotePolicy(
        OpenPIRemoteConfig(
            device="cpu",
            enable_rtc=True,
            rtc_inference_delay=4,
            rtc_execution_horizon=5,
            rtc_max_guidance_weight=6.0,
            rtc_prefix_attention_schedule="EXP",
            actions_per_chunk=2,
        )
    )

    policy.select_action(make_batch())

    control = policy._client.calls[0]["openpi_rtc"]
    assert control == {
        "timestep": 0,
        "actions_per_chunk": 2,
        "inference_delay": 4,
        "execution_horizon": 5,
        "max_guidance_weight": 6.0,
        "prefix_attention_schedule": "EXP",
    }


def test_missing_actions_raises_clear_error(monkeypatch):
    class MissingActionsClient(FakeWebsocketClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.responses = [{"not_actions": np.zeros((2, 7), dtype=np.float32)}]

    monkeypatch.setattr(
        "lerobot.policies.openpi_remote.modeling_openpi_remote.WebsocketClientPolicy",
        MissingActionsClient,
    )
    policy = OpenPIRemotePolicy(OpenPIRemoteConfig(actions_per_chunk=2, device="cpu"))

    with pytest.raises(KeyError, match="actions"):
        policy.predict_action_chunk(make_batch())
```

- [ ] **Step 2: Run adapter tests to verify they fail**

Run:

```bash
pytest -q tests/policies/openpi_remote/test_openpi_remote.py
```

Expected: FAIL because the policy stub lacks websocket client, conversion, caching, RTC metadata, and response validation.

- [ ] **Step 3: Implement adapter behavior**

Replace `src/lerobot/policies/openpi_remote/modeling_openpi_remote.py` with:

```python
#!/usr/bin/env python

from collections import deque
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lerobot.policies.openpi_remote.configuration_openpi_remote import OpenPIRemoteConfig
from lerobot.policies.pretrained import PreTrainedPolicy

try:
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
except Exception:
    WebsocketClientPolicy = None


def _require_batch_size_one(value: Tensor, key: str) -> Tensor:
    if value.ndim == 0:
        raise ValueError(f"`{key}` must include a batch dimension.")
    if value.shape[0] != 1:
        raise ValueError(f"openpi_remote only supports batch size 1, got {value.shape[0]} for `{key}`.")
    return value[0]


def _tensor_to_numpy(value: Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _image_to_hwc(value: Tensor) -> np.ndarray:
    image = _require_batch_size_one(value, "image")
    if image.ndim != 3:
        raise ValueError(f"Expected image tensor rank 3 after batch removal, got shape {tuple(image.shape)}.")
    array = _tensor_to_numpy(image)
    if array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    return array


def _task_to_prompt(task: Any) -> str:
    if isinstance(task, (list, tuple)):
        task = task[0] if task else ""
    if isinstance(task, np.ndarray):
        task = task.item() if task.shape == () else task.tolist()[0]
    if isinstance(task, bytes):
        return task.decode("utf-8")
    return "" if task is None else str(task)


class OpenPIRemotePolicy(PreTrainedPolicy):
    config_class = OpenPIRemoteConfig
    name = "openpi_remote"

    def __init__(self, config: OpenPIRemoteConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self._client = None
        self._action_queue: deque[Tensor] = deque()
        self._local_timestep = 0
        self._dummy = nn.Parameter(torch.empty(0), requires_grad=False)

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if WebsocketClientPolicy is None:
            raise ImportError(
                "openpi_remote policy requires openpi-client. Install the local package or add "
                "/home/phl/workspace/openpi/packages/openpi-client/src to PYTHONPATH."
            )
        try:
            self._client = WebsocketClientPolicy(
                host=self.config.host,
                port=self.config.port,
                api_key=self.config.api_key,
            )
        except Exception as exc:
            raise ConnectionError(
                "Failed to connect to OpenPI websocket policy server at "
                f"{self.config.host}:{self.config.port}. Start /home/phl/workspace/openpi/"
                "piperx_runs/03_serve_pi05_piperx_v30.sh first."
            ) from exc
        return self._client

    def get_optim_params(self) -> dict:
        return {}

    def reset(self):
        self._action_queue.clear()
        self._local_timestep = 0
        if self._client is not None and hasattr(self._client, "reset"):
            self._client.reset()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("openpi_remote is an inference-only policy.")

    def _build_openpi_observation(self, batch: dict[str, Any]) -> dict[str, Any]:
        missing = [
            key
            for key in (self.config.state_key, self.config.base_image_key, self.config.wrist_image_key)
            if key not in batch
        ]
        if missing:
            raise KeyError(
                "OpenPI remote observation is missing required keys "
                f"{missing}. Check robot camera names or --dataset.rename_map."
            )

        state_tensor = _require_batch_size_one(batch[self.config.state_key], self.config.state_key)
        obs = {
            self.config.state_key: _tensor_to_numpy(state_tensor),
            self.config.base_image_key: _image_to_hwc(batch[self.config.base_image_key]),
            self.config.wrist_image_key: _image_to_hwc(batch[self.config.wrist_image_key]),
            self.config.prompt_key: _task_to_prompt(batch.get("task")),
        }
        if self.config.enable_rtc:
            control = {
                "timestep": self._local_timestep,
                "actions_per_chunk": self.config.actions_per_chunk,
                "execution_horizon": self.config.rtc_execution_horizon,
                "max_guidance_weight": self.config.rtc_max_guidance_weight,
                "prefix_attention_schedule": self.config.rtc_prefix_attention_schedule,
            }
            if self.config.rtc_inference_delay is not None:
                control["inference_delay"] = self.config.rtc_inference_delay
            obs[self.config.rtc_control_key] = control
        return obs

    def _response_to_chunk(self, response: dict[str, Any]) -> Tensor:
        if "actions" not in response:
            raise KeyError("OpenPI response did not contain 'actions'.")
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim == 2:
            actions = actions[None, ...]
        if actions.ndim != 3:
            raise ValueError(f"OpenPI actions must be rank 2 or 3, got shape {actions.shape}.")
        if actions.shape[-1] < self.config.action_dim:
            raise ValueError(
                f"OpenPI action width {actions.shape[-1]} is smaller than configured action_dim {self.config.action_dim}."
            )
        actions = actions[:, : self.config.actions_per_chunk, : self.config.action_dim]
        return torch.as_tensor(actions, dtype=torch.float32, device=self.config.device)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        client = self._ensure_client()
        obs = self._build_openpi_observation(batch)
        response = client.infer(obs)
        return self._response_to_chunk(response)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        if len(self._action_queue) == 0:
            chunk = self.predict_action_chunk(batch, **kwargs)
            self._action_queue.extend(chunk.transpose(0, 1))
        action = self._action_queue.popleft()
        self._local_timestep += 1
        return action
```

- [ ] **Step 4: Run adapter tests to verify they pass**

Run:

```bash
pytest -q tests/policies/openpi_remote/test_openpi_remote.py
```

Expected: PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/lerobot/policies/openpi_remote/modeling_openpi_remote.py tests/policies/openpi_remote/test_openpi_remote.py
git commit -m "feat: add OpenPI websocket policy adapter"
```

---

### Task 3: Add Identity Processors And Factory Dispatch

**Files:**
- Create: `src/lerobot/policies/openpi_remote/processor_openpi_remote.py`
- Modify: `src/lerobot/policies/openpi_remote/__init__.py`
- Modify: `src/lerobot/policies/factory.py`
- Test: `tests/policies/openpi_remote/test_openpi_remote.py`

- [ ] **Step 1: Add failing processor factory test**

Append to `tests/policies/openpi_remote/test_openpi_remote.py`:

```python
from lerobot.policies.factory import make_pre_post_processors


def test_openpi_remote_processors_are_identity_pipelines():
    cfg = OpenPIRemoteConfig(device="cpu")
    cfg.validate_features()
    preprocessor, postprocessor = make_pre_post_processors(cfg)
    batch = make_batch()
    action = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.float32)

    processed_batch = preprocessor(batch)
    processed_action = postprocessor(action)

    assert processed_batch.keys() == batch.keys()
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(processed_batch[key], value)
        else:
            assert processed_batch[key] == value
    torch.testing.assert_close(processed_action, action)
```

- [ ] **Step 2: Run processor test to verify it fails**

Run:

```bash
pytest -q tests/policies/openpi_remote/test_openpi_remote.py::test_openpi_remote_processors_are_identity_pipelines
```

Expected: FAIL because `make_pre_post_processors()` does not dispatch to an OpenPI remote processor factory.

- [ ] **Step 3: Implement identity processors**

Create `src/lerobot/policies/openpi_remote/processor_openpi_remote.py`:

```python
#!/usr/bin/env python

from typing import Any

from lerobot.policies.openpi_remote.configuration_openpi_remote import OpenPIRemoteConfig
from lerobot.processor import IdentityProcessorStep, PolicyAction, PolicyProcessorPipeline
from lerobot.processor.converters import (
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME


def make_openpi_remote_pre_post_processors(
    config: OpenPIRemoteConfig,
    dataset_stats: dict | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=[IdentityProcessorStep()],
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=[IdentityProcessorStep()],
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )
```

Update `src/lerobot/policies/openpi_remote/__init__.py`:

```python
from .configuration_openpi_remote import OpenPIRemoteConfig
from .modeling_openpi_remote import OpenPIRemotePolicy
from .processor_openpi_remote import make_openpi_remote_pre_post_processors

__all__ = ["OpenPIRemoteConfig", "OpenPIRemotePolicy", "make_openpi_remote_pre_post_processors"]
```

- [ ] **Step 4: Add processor dispatch to factory**

In `src/lerobot/policies/factory.py`, add an `elif` before `PI0Config`:

```python
    elif isinstance(policy_cfg, OpenPIRemoteConfig):
        from lerobot.policies.openpi_remote.processor_openpi_remote import (
            make_openpi_remote_pre_post_processors,
        )

        processors = make_openpi_remote_pre_post_processors(
            config=policy_cfg,
            dataset_stats=kwargs.get("dataset_stats"),
        )
```

- [ ] **Step 5: Run processor and full adapter tests**

Run:

```bash
pytest -q tests/policies/openpi_remote/test_openpi_remote.py
```

Expected: PASS.

- [ ] **Step 6: Commit Task 3**

```bash
git add src/lerobot/policies/factory.py src/lerobot/policies/openpi_remote tests/policies/openpi_remote/test_openpi_remote.py
git commit -m "feat: add OpenPI remote processors"
```

---

### Task 4: Guard Unsupported ACP Inference In Recording

**Files:**
- Modify: `src/lerobot/scripts/lerobot_record.py`
- Modify: `tests/test_control_robot.py`

- [ ] **Step 1: Add failing ACP guard test**

Add imports near the top of `tests/test_control_robot.py`:

```python
from lerobot.policies.openpi_remote import OpenPIRemoteConfig
```

Append a test near existing ACP config tests:

```python
def test_record_rejects_acp_inference_for_openpi_remote(tmp_path):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "openpi_acp_guard",
        num_episodes=1,
        episode_time_s=0.1,
        reset_time_s=0,
        push_to_hub=False,
    )
    cfg = RecordConfig(
        robot=robot_cfg,
        dataset=dataset_cfg,
        teleop=teleop_cfg,
        policy=OpenPIRemoteConfig(device="cpu"),
        play_sounds=False,
        acp_inference=ACPInferenceConfig(enable=True, use_cfg=False, cfg_beta=1.0),
    )

    with pytest.raises(ValueError, match="openpi_remote"):
        record(cfg)
```

- [ ] **Step 2: Run guard test to verify it fails**

Run:

```bash
pytest -q tests/test_control_robot.py::test_record_rejects_acp_inference_for_openpi_remote
```

Expected: FAIL because `record()` does not reject ACP inference for the remote policy before trying to make/connect policy.

- [ ] **Step 3: Implement early guard in `record()`**

In `src/lerobot/scripts/lerobot_record.py`, immediately after the existing `require_episode_success_label` check in `record(cfg)`:

```python
    if cfg.policy is not None and cfg.policy.type == "openpi_remote" and cfg.acp_inference.enable:
        raise ValueError(
            "`acp_inference.enable=true` is not supported with `policy.type=openpi_remote`. "
            "OpenPI remote prompt conditioning should be controlled through `dataset.single_task`; "
            "human intervention frames are still recorded for ACP dataset construction."
        )
```

- [ ] **Step 4: Run guard test to verify it passes**

Run:

```bash
pytest -q tests/test_control_robot.py::test_record_rejects_acp_inference_for_openpi_remote
```

Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```bash
git add src/lerobot/scripts/lerobot_record.py tests/test_control_robot.py
git commit -m "fix: reject ACP inference for OpenPI remote policy"
```

---

### Task 5: Document OpenPI Remote HIL Usage

**Files:**
- Modify: `piper_x_runs/USAGE.md`

- [ ] **Step 1: Add usage documentation**

Add this section after the rollout/HIL section in `piper_x_runs/USAGE.md`:

```markdown
## OpenPI JAX pi0.5 远程人在回路

如果策略是在 `/home/phl/workspace/openpi` 里训练的 JAX pi0.5 checkpoint，不要在 Evo-RL 进程里加载权重。先启动 OpenPI websocket server：

```bash
cd /home/phl/workspace/openpi
export OPENPI_PIPERX_CONFIG=pi05_piperx_v30_lora
export OPENPI_PIPERX_CHECKPOINT_DIR=/home/phl/workspace/openpi/checkpoints/pi05_piperx_v30_lora/pickup_round1_300_lora_b2/1000
./piperx_runs/03_serve_pi05_piperx_v30.sh --rtc-enabled
```

再在 Evo-RL 里启动 `lerobot-human-inloop-record`，策略类型改为 `openpi_remote`：

```bash
cd /home/phl/workspace/fmc3-robotlab
export PYTHONPATH=/home/phl/workspace/openpi/packages/openpi-client/src:$PYTHONPATH
PYTHONPATH=src:$PYTHONPATH python -m lerobot.scripts.lerobot_human_inloop_record \
  --robot.type=piperx_follower \
  --teleop.type=piperx_leader \
  --dataset.repo_id=fmc3/pickup_round2_openpi_hil \
  --dataset.root=/home/phl/workspace/dataset/Robot/piperx \
  --dataset.single_task="pick up the object" \
  --policy.type=openpi_remote \
  --policy.host=127.0.0.1 \
  --policy.port=8000 \
  --policy.action_dim=7 \
  --policy.action_horizon=10 \
  --policy.actions_per_chunk=10 \
  --policy.enable_rtc=true \
  --dataset.push_to_hub=false
```

`i` 仍然切换人工接管，`s`/`f` 仍然标记 episode 成功或失败。保存的数据集仍会包含 `complementary_info.policy_action`、`complementary_info.is_intervention`、`complementary_info.state`、`complementary_info.collector_policy_id` 和 `episode_success`。
```

- [ ] **Step 2: Run markdown-adjacent smoke check**

Run:

```bash
rg -n "OpenPI JAX pi0.5|openpi_remote|03_serve_pi05_piperx_v30" piper_x_runs/USAGE.md
```

Expected: Finds the new section and commands.

- [ ] **Step 3: Commit Task 5**

```bash
git add piper_x_runs/USAGE.md
git commit -m "docs: add OpenPI remote HIL usage"
```

---

### Task 6: Focused Verification

**Files:**
- No new file edits unless verification reveals a defect.

- [ ] **Step 1: Run all focused OpenPI remote tests**

Run:

```bash
pytest -q tests/policies/openpi_remote/test_openpi_remote.py tests/policies/test_policy_registry_port.py tests/test_control_robot.py::test_record_rejects_acp_inference_for_openpi_remote
```

Expected: PASS.

- [ ] **Step 2: Run import smoke test without OpenPI client**

Run:

```bash
python - <<'PY'
from lerobot.policies.factory import make_policy_config, get_policy_class
cfg = make_policy_config("openpi_remote")
cls = get_policy_class("openpi_remote")
print(cfg.type, cls.__name__)
PY
```

Expected output:

```text
openpi_remote OpenPIRemotePolicy
```

- [ ] **Step 3: Optional real server smoke test**

Only run when the OpenPI server is already running on port 8000:

```bash
PYTHONPATH=/home/phl/workspace/openpi/packages/openpi-client/src:src python - <<'PY'
import torch
from lerobot.policies.openpi_remote import OpenPIRemoteConfig, OpenPIRemotePolicy

policy = OpenPIRemotePolicy(OpenPIRemoteConfig(host="127.0.0.1", port=8000, enable_rtc=True))
batch = {
    "observation.state": torch.zeros(1, 7),
    "observation.images.top": torch.zeros(1, 3, 224, 224),
    "observation.images.left_wrist": torch.zeros(1, 3, 224, 224),
    "task": ["pick up the object"],
}
action = policy.select_action(batch)
print(tuple(action.shape))
PY
```

Expected output:

```text
(1, 7)
```

- [ ] **Step 4: Commit any verification fixes**

If Step 1 or Step 2 reveals a defect, fix it with the smallest change, rerun the failed command, and commit:

```bash
git add <fixed-files>
git commit -m "fix: stabilize OpenPI remote adapter"
```

If no defects are found, no commit is needed.
