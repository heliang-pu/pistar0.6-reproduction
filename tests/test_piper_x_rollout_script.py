import os
import stat
import subprocess
from pathlib import Path


def _fake_python(path: Path) -> Path:
    fake_python = path / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"-c\" ]; then echo 2; exit 0; fi\n"
        "printf 'EVO_RL_ROOT=%s\\n' \"${EVO_RL_ROOT:-}\"\n"
        "printf 'PYTHONPATH=%s\\n' \"${PYTHONPATH:-}\"\n"
        "printf '%s\\n' \"$@\"\n"
        "exit 0\n"
    )
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)
    return fake_python


def test_rollout_resume_requires_existing_local_dataset(tmp_path):
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\necho FAKED_PYTHON_CALLED\nexit 42\n")
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env.update(
        {
            "POLICY_PATH": str(policy_path),
            "PYTHON_BIN": str(fake_python),
            "ROLLOUT_DATASET_ROOT": str(tmp_path / "missing_dataset"),
            "ROLLOUT_RESUME": "true",
        }
    )

    result = subprocess.run(
        ["bash", "piper_x_runs/07_rollout_round2_hil.sh"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 1
    assert "ROLLOUT_RESUME=true" in result.stdout
    assert "meta/info.json" in result.stdout
    assert "FAKED_PYTHON_CALLED" not in result.stdout


def test_rollout_defaults_to_gravity_comp_intervention_without_hil_ratio_override(tmp_path):
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    dataset_root = tmp_path / "dataset"
    meta_dir = dataset_root / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text('{"total_episodes": 2}\n')
    fake_python = _fake_python(tmp_path)

    env = os.environ.copy()
    env.update(
        {
            "POLICY_PATH": str(policy_path),
            "PYTHON_BIN": str(fake_python),
            "ROLLOUT_DATASET_ROOT": str(dataset_root),
            "ROLLOUT_RESUME": "true",
            "DISPLAY_DATA": "false",
            "USE_CAMERAS": "1",
        }
    )
    env.pop("LEADER_INTERVENTION_MANUAL_CONTROL", None)
    env.pop("LEADER_MANUAL_CONTROL_MODE", None)

    result = subprocess.run(
        ["bash", "piper_x_runs/07_rollout_round2_hil.sh"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 0
    assert "intervention_manual_control=true" in result.stdout
    assert "manual_control_mode=gravity_comp" in result.stdout
    assert "failure_reset_duration_s=10" in result.stdout
    assert "--intervention_manual_control=true" in result.stdout
    assert "--teleop.command_high_follow=true" in result.stdout
    assert "--teleop.manual_control_mode=gravity_comp" in result.stdout
    assert "--teleop.gravity_comp_tx_ratio=" not in result.stdout
    assert "--teleop.gravity_comp_torque_limit=" not in result.stdout
    assert "--teleop.gravity_comp_ramp_s=" not in result.stdout
    assert "--failure_reset_duration_s=10" in result.stdout


def test_rollout_rejects_runtime_teaching_role_switch(tmp_path):
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    dataset_root = tmp_path / "dataset"
    meta_dir = dataset_root / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text('{"total_episodes": 2}\n')
    fake_python = _fake_python(tmp_path)

    env = os.environ.copy()
    env.update(
        {
            "POLICY_PATH": str(policy_path),
            "PYTHON_BIN": str(fake_python),
            "ROLLOUT_DATASET_ROOT": str(dataset_root),
            "ROLLOUT_RESUME": "true",
            "DISPLAY_DATA": "false",
            "USE_CAMERAS": "1",
            "LEADER_INTERVENTION_MANUAL_CONTROL": "true",
            "LEADER_MANUAL_CONTROL_MODE": "teaching",
        }
    )

    result = subprocess.run(
        ["bash", "piper_x_runs/07_rollout_round2_hil.sh"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 1
    assert "不支持在 HIL 中实时切到 teaching/0xFA" in result.stdout
    assert "--intervention_manual_control=true" not in result.stdout


def test_verify_teleop_defaults_to_gravity_comp_manual_control(tmp_path):
    fake_python = _fake_python(tmp_path)
    env = os.environ.copy()
    env.update({"PYTHON_BIN": str(fake_python)})
    env.pop("EVO_RL_ROOT", None)
    env.pop("LEADER_MANUAL_CONTROL_MODE", None)
    repo_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        ["bash", "piper_x_runs/01_verify_teleop.sh"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 0
    assert "--teleop.manual_control=true" in result.stdout
    assert "--teleop.manual_control_mode=gravity_comp" in result.stdout
    assert "--teleop.gravity_comp_tx_ratio=" not in result.stdout
    assert "--teleop.gravity_comp_torque_limit=" not in result.stdout
    assert "--teleop.gravity_comp_ramp_s=" not in result.stdout
    assert f"EVO_RL_ROOT={repo_root}" in result.stdout
    assert f"{repo_root / 'src'}" in result.stdout
    assert "/home/phl/workspace/Evo-RL/src" not in result.stdout


def test_collect_data_defaults_to_gravity_comp_manual_control(tmp_path):
    fake_python = _fake_python(tmp_path)
    env = os.environ.copy()
    env.update(
        {
            "PYTHON_BIN": str(fake_python),
            "DISPLAY_DATA": "false",
            "USE_CAMERAS": "1",
            "DATASET_ROOT": str(tmp_path / "dataset"),
        }
    )
    env.pop("LEADER_MANUAL_CONTROL_MODE", None)

    result = subprocess.run(
        ["bash", "piper_x_runs/02_collect_data.sh"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 0
    assert "--teleop.manual_control=true" in result.stdout
    assert "--teleop.manual_control_mode=gravity_comp" in result.stdout
    assert "--teleop.gravity_comp_tx_ratio=" not in result.stdout
    assert "--teleop.gravity_comp_torque_limit=" not in result.stdout
    assert "--teleop.gravity_comp_ramp_s=" not in result.stdout
