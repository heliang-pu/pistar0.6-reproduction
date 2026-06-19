# OpenPI Remote Human-In-Loop Design

## Goal

Enable `lerobot-human-inloop-record` in Evo-RL to use a pi0.5 JAX policy trained and served from `/home/phl/workspace/openpi`, while preserving the existing human-in-the-loop recording behavior:

- `i` toggles human intervention.
- `s` and `f` mark episode success or failure.
- Dataset frames continue to store `action`, `complementary_info.policy_action`, `complementary_info.is_intervention`, `complementary_info.state`, and `complementary_info.collector_policy_id`.
- The existing policy-to-teleop feedback path and failure reset behavior continue to work.

The OpenPI model remains out-of-process. Evo-RL connects to an already running OpenPI websocket policy server.

## Selected Approach

Add a new LeRobot policy type named `openpi_remote`.

This policy is a remote inference adapter. It implements the narrow interface that `record_loop()` already uses for policies: `reset()`, `select_action()`, `predict_action_chunk()`, and `config.device/use_amp`. It does not load JAX checkpoints and does not depend on JAX inside the Evo-RL environment.

Users will start OpenPI separately, for example:

```bash
cd /home/phl/workspace/openpi
export OPENPI_PIPERX_CONFIG=pi05_piperx_v30_lora
export OPENPI_PIPERX_CHECKPOINT_DIR=/home/phl/workspace/openpi/checkpoints/pi05_piperx_v30_lora/pickup_round1_300_lora_b2/1000
./piperx_runs/03_serve_pi05_piperx_v30.sh --rtc-enabled
```

Then record from Evo-RL:

```bash
cd /home/phl/workspace/fmc3-robotlab
PYTHONPATH=src python -m lerobot.scripts.lerobot_human_inloop_record \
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
  --policy.enable_rtc=true
```

The exact robot and teleop flags remain the user's existing PiPER-X flags. The new behavior is only the policy adapter.

## Non-Goals

- Do not load OpenPI JAX checkpoints directly in Evo-RL.
- Do not convert JAX checkpoints to PyTorch or LeRobot safetensors.
- Do not rewrite `record_loop()`'s intervention state machine.
- Do not replace OpenPI's websocket protocol with LeRobot gRPC async inference.
- Do not add a training path for `openpi_remote`; it is rollout/record only.

## Architecture

### New Package

Create `src/lerobot/policies/openpi_remote/` with:

- `configuration_openpi_remote.py`: defines `OpenPIRemoteConfig`.
- `modeling_openpi_remote.py`: defines `OpenPIRemotePolicy`.
- `processor_openpi_remote.py`: returns identity-style pre/post processors compatible with the existing inference pipeline.
- `__init__.py`: exports the config, policy, and processor factory.

Register `OpenPIRemoteConfig` with `@PreTrainedConfig.register_subclass("openpi_remote")`.

Add `openpi_remote` to `policies/factory.py`:

- `get_policy_class("openpi_remote")` returns `OpenPIRemotePolicy`.
- `make_policy_config("openpi_remote", ...)` returns `OpenPIRemoteConfig`.
- `make_pre_post_processors()` dispatches to `make_openpi_remote_pre_post_processors()`.

### Configuration

`OpenPIRemoteConfig` should include:

- `host: str = "127.0.0.1"`
- `port: int = 8000`
- `api_key: str | None = None`
- `action_dim: int = 7`
- `action_horizon: int = 10`
- `actions_per_chunk: int = 10`
- `state_key: str = "observation.state"`
- `base_image_key: str = "observation.images.top"`
- `wrist_image_key: str = "observation.images.left_wrist"`
- `prompt_key: str = "prompt"`
- `enable_rtc: bool = False`
- `rtc_control_key: str = "openpi_rtc"`
- `rtc_fps: int = 30`
- `rtc_inference_delay: int | None = None`
- `rtc_execution_horizon: int = 10`
- `rtc_max_guidance_weight: float = 10.0`
- `rtc_prefix_attention_schedule: str = "EXP"`
- `connection_timeout_s: float = 10.0`

The config validates:

- `port` is 1 through 65535.
- `action_dim`, `action_horizon`, `actions_per_chunk`, `rtc_fps`, and `rtc_execution_horizon` are positive.
- `actions_per_chunk <= action_horizon`.
- `rtc_prefix_attention_schedule` is one of `ZEROS`, `ONES`, `LINEAR`, `EXP`.

`validate_features()` should provide default input and output feature shapes for the PiperX single-arm contract:

- `observation.state`: shape `(7,)`
- `observation.images.top`: visual
- `observation.images.left_wrist`: visual
- `action`: shape `(7,)`

When dataset metadata is available through `make_policy()`, existing feature inference can overwrite or validate these shapes. The adapter should avoid requiring the OpenPI checkpoint directory because the server owns checkpoint loading.

### Policy Behavior

`OpenPIRemotePolicy` should:

- Lazily connect to `openpi_client.websocket_client_policy.WebsocketClientPolicy`.
- Keep a local deque of returned actions, similar to chunking policies.
- On `reset()`, clear the local action queue and call the websocket client's `reset()` when available.
- On `select_action(batch)`, return the next queued action; if the queue is empty, request a new action chunk from the OpenPI server.
- On `predict_action_chunk(batch)`, request a fresh chunk and return a tensor of shape `[1, T, action_dim]`.

The adapter converts Evo-RL batch tensors into OpenPI websocket input:

- `observation.images.top`: image array in HWC `uint8` or float format accepted by OpenPI's `_parse_image()`.
- `observation.images.left_wrist`: image array in HWC `uint8` or float format accepted by OpenPI's `_parse_image()`.
- `observation.state`: 1D numpy array with `action_dim` or state width.
- `prompt`: task string from `batch["task"]`; if the value is a list, use the first item.

OpenPI's existing `LeRobotSingleArmDataConfig` repacks these LeRobot v3 keys internally:

- `observation.images.top` -> `observation/image`
- `observation.images.left_wrist` -> `observation/wrist_image`
- `observation.state` -> `observation/state`
- `prompt` -> `prompt`

The OpenPI server returns `{"actions": array}`. The adapter converts it to a float32 torch tensor, ensures a batch dimension, crops to `action_dim`, and caches the first `actions_per_chunk` actions.

### RTC

If `enable_rtc=false`, the adapter sends only normal observation keys.

If `enable_rtc=true`, the adapter adds:

```python
{
    "openpi_rtc": {
        "timestep": <local_action_timestep>,
        "actions_per_chunk": <actions_per_chunk>,
        "inference_delay": <rtc_inference_delay if set>,
        "execution_horizon": <rtc_execution_horizon>,
        "max_guidance_weight": <rtc_max_guidance_weight>,
        "prefix_attention_schedule": <rtc_prefix_attention_schedule>,
    }
}
```

The OpenPI server must be started with RTC enabled for this to have an effect. If the server is not RTC-enabled, these keys are ignored only if the server-side policy accepts them. The recommended command starts the server with `--rtc-enabled`.

The adapter tracks a monotonically increasing local action timestep. It increments once per `select_action()` returned to `record_loop()`. `reset()` sets it back to zero.

### Integration With Human-In-Loop Recording

No HIL state-machine rewrite is required.

`lerobot-human-inloop-record` already sets:

- `policy_sync_to_teleop = cfg.policy is not None`
- `intervention_state_machine_enabled = cfg.policy is not None`
- outcome labeling enabled
- collector policy IDs enabled

With `--policy.type=openpi_remote`, `cfg.policy is not None`, so the existing path runs:

1. `record()` creates the dataset with HIL-compatible features.
2. `make_policy()` creates `OpenPIRemotePolicy`.
3. `record_loop()` calls the existing `_predict_policy_action_with_acp_inference()` path.
4. The adapter returns a policy tensor.
5. `make_robot_action()` maps tensor dimensions to dataset action names.
6. Intervention selects between policy and teleop action.
7. Dataset storage remains unchanged.

ACP inference should be disabled for `openpi_remote` initially. If `--acp_inference.enable=true` is used, fail fast with a clear error explaining that remote OpenPI CFG/ACP inference is not implemented in the adapter. Prompt conditioning can be done by changing `--dataset.single_task`; ACP training data collection still works because intervention frames are recorded.

### Dependencies

Evo-RL should not depend on the full OpenPI package. The adapter only needs the local OpenPI client package at `/home/phl/workspace/openpi/packages/openpi-client`.

Do not add a mandatory project dependency. Import `openpi_client.websocket_client_policy.WebsocketClientPolicy` lazily inside the policy. This keeps normal Evo-RL imports working even when the OpenPI client is absent. For real use, the operator can make the client importable by installing the local package or by adding it to `PYTHONPATH`:

```bash
export PYTHONPATH=/home/phl/workspace/openpi/packages/openpi-client/src:$PYTHONPATH
```

If the client import is missing, raise:

```text
openpi_remote policy requires openpi-client. Install the optional dependency or add /home/phl/workspace/openpi/packages/openpi-client/src to PYTHONPATH.
```

This allows the rest of Evo-RL to import without OpenPI client dependencies.

## Error Handling

Connection errors:

- On first inference, if the websocket connection cannot be established within `connection_timeout_s`, raise a `ConnectionError` mentioning host, port, and the expected OpenPI server command.
- During recording, transient `ConnectionError`s are already retried by `record_loop()` through `run_with_connection_retry()`.

Missing observation fields:

- Raise a `KeyError` that lists the missing configured keys and suggests checking robot camera names or `--dataset.rename_map`.

Bad server response:

- If `actions` is missing, raise `KeyError("OpenPI response did not contain 'actions'")`.
- If actions are not rank 2 or rank 3, raise `ValueError` with the received shape.
- If the final action width is smaller than `action_dim`, raise `ValueError` with both dimensions.

Batch constraints:

- Only batch size 1 is supported for real robot recording. If a tensor has batch size other than 1, raise `ValueError`.

ACP constraints:

- `openpi_remote` does not support ACP CFG inference through `_predict_policy_action_with_acp_inference()`. The implementation should detect `acp_inference.enable` in `record()` when `cfg.policy.type == "openpi_remote"` and reject it before connecting to the robot.

## Testing

Unit tests should avoid a real OpenPI server, JAX, GPU, and robot hardware.

Add `tests/policies/openpi_remote/test_openpi_remote.py`:

- Test config validation rejects invalid ports, non-positive action dimensions, `actions_per_chunk > action_horizon`, and invalid RTC schedules.
- Test `select_action()` maps a LeRobot-style tensor batch to websocket input keys and converts images to HWC numpy arrays.
- Test returned `[T, action_dim]` actions are cached and served one step at a time.
- Test `predict_action_chunk()` returns `[1, T, action_dim]`.
- Test `reset()` clears the action queue and resets the local timestep.
- Test RTC metadata is included when `enable_rtc=true`.
- Test missing `actions` in the websocket response raises the expected `KeyError`.

Add or extend `tests/test_control_robot.py`:

- Use a fake `OpenPIRemotePolicy` or monkeypatched factory to run `record_loop()` with a policy and teleop.
- Assert the dataset frame still stores:
  - executed `action`
  - `complementary_info.policy_action`
  - `complementary_info.is_intervention`
  - `complementary_info.collector_policy_id`

Add `tests/policies/test_policy_registry_port.py` coverage:

- Assert `openpi_remote` is a known `PreTrainedConfig` choice.
- Assert `get_policy_class("openpi_remote")` returns the adapter class.

## Documentation

Add a short section to `docs/pistar06_piperx_single_arm_pipeline.md` or `piper_x_runs/USAGE.md` describing:

1. Start OpenPI server in `/home/phl/workspace/openpi`.
2. Start `lerobot-human-inloop-record` with `--policy.type=openpi_remote`.
3. Use `i` for intervention and `s/f` for episode outcome as before.
4. Confirm the output dataset contains HIL columns with `lerobot-dataset-report`.

## Success Criteria

- `pytest tests/policies/openpi_remote/test_openpi_remote.py -q` passes.
- Relevant registry and HIL tests pass.
- A dry-run with a mocked websocket client can record at least one frame with HIL columns.
- With a real OpenPI server running, `lerobot-human-inloop-record --policy.type=openpi_remote ...` can execute policy actions until the user toggles intervention, and saved frames distinguish policy and human action sources.
