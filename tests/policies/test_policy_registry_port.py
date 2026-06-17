import importlib.util

import pytest

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_policy_config


EXPECTED_POLICY_NAMES = {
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

OPTIONAL_POLICY_CLASS_DEPS = {
    "wall_x": ("peft",),
}


def test_evo_rl_and_lerobot_policy_names_are_registered():
    assert EXPECTED_POLICY_NAMES.issubset(set(PreTrainedConfig.get_known_choices()))


@pytest.mark.parametrize("policy_type", sorted(EXPECTED_POLICY_NAMES))
def test_evo_rl_and_lerobot_policy_configs_resolve(policy_type: str):
    cfg = make_policy_config(policy_type)
    assert cfg.type == policy_type


@pytest.mark.parametrize("policy_type", sorted(EXPECTED_POLICY_NAMES))
def test_evo_rl_and_lerobot_policy_classes_resolve(policy_type: str):
    for dep in OPTIONAL_POLICY_CLASS_DEPS.get(policy_type, ()):
        if importlib.util.find_spec(dep) is None:
            pytest.skip(f"{policy_type} requires optional dependency '{dep}'")

    policy_cls = get_policy_class(policy_type)
    assert isinstance(policy_cls.__name__, str)
