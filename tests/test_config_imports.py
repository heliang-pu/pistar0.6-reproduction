import os
import subprocess
import sys


def test_dataset_report_import_does_not_trigger_config_optimizer_cycle():
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"

    result = subprocess.run(
        [sys.executable, "-c", "import lerobot.scripts.lerobot_dataset_report"],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
