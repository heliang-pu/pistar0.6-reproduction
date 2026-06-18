import os
import stat
import subprocess
from pathlib import Path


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


def test_rollout_defaults_to_linked_teaching_intervention_without_mit_or_role_switch(tmp_path):
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    dataset_root = tmp_path / "dataset"
    meta_dir = dataset_root / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text('{"total_episodes": 2}\n')
    fake_python = tmp_path / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"-c\" ]; then echo 2; exit 0; fi\n"
        "printf '%s\\n' \"$@\"\n"
        "exit 0\n"
    )
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)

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
    assert "manual_control_mode=linked_teaching" in result.stdout
    assert "failure_reset_duration_s=10" in result.stdout
    assert "--intervention_manual_control=true" in result.stdout
    assert "--teleop.command_high_follow=true" in result.stdout
    assert "--teleop.manual_control_mode=linked_teaching" in result.stdout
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
    fake_python = tmp_path / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"-c\" ]; then echo 2; exit 0; fi\n"
        "printf '%s\\n' \"$@\"\n"
        "exit 0\n"
    )
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)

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
