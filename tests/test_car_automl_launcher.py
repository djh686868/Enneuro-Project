import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

if sys.platform != "linux":
    raise unittest.SkipTest("the cron launcher targets Linux")

from demos import launch_car_automl_when_idle as launcher


class CarAutoMLLauncherTests(unittest.TestCase):
    def test_requires_the_same_gpu_to_stay_idle_and_rejects_high_memory_at_zero_utilization(self):
        args = SimpleNamespace(samples=2, sample_interval=2, max_used_mib=1024,
                               min_free_mib=8192, max_utilization=5)
        idle_0 = ("GPU-idle-0", 24576, 512, 0)
        idle_2 = ("GPU-idle-2", 24576, 256, 3)
        busy_2 = ("GPU-idle-2", 24576, 22000, 0)
        busy_0 = ("GPU-idle-0", 24576, 512, 100)
        alternating = [{0: idle_0, 2: busy_2}, {0: busy_0, 2: idle_2}]
        with redirect_stdout(io.StringIO()), patch.object(launcher, "gpu_status", side_effect=alternating), \
                patch.object(launcher.time, "sleep") as confirm:
            self.assertIsNone(launcher.choose_gpu(args))
            confirm.assert_called_once_with(2)
        both = [{0: idle_0, 2: idle_2}] * 2
        with redirect_stdout(io.StringIO()), patch.object(launcher, "gpu_status", side_effect=both) as sample, \
                patch.object(launcher.time, "sleep") as confirm:
            self.assertEqual(launcher.choose_gpu(args), (2, "GPU-idle-2"))
            self.assertEqual(sample.call_count, 2)
            confirm.assert_called_once_with(2)

    def test_busy_cards_skip_without_waiting_for_confirmation(self):
        args = SimpleNamespace(samples=2, sample_interval=2, max_used_mib=1024,
                               min_free_mib=8192, max_utilization=5)
        busy = {0: ("GPU-0", 24576, 23150, 0), 2: ("GPU-2", 24576, 300, 90)}
        with redirect_stdout(io.StringIO()), patch.object(launcher, "gpu_status", return_value=busy) as sample, \
                patch.object(launcher.time, "sleep") as confirm:
            self.assertIsNone(launcher.choose_gpu(args))
            sample.assert_called_once_with()
            confirm.assert_not_called()

    def test_launch_limits_cuda_to_selected_uuid_and_does_not_repeat_after_success(self):
        def train(command, *, cwd, env, pass_fds):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-idle-2")
            self.assertEqual(command[command.index("--device-id") + 1], "0")
            self.assertEqual(command[command.index("--trials") + 1], "1")
            self.assertEqual(cwd, launcher.ROOT)
            self.assertEqual(len(pass_fds), 1)
            os.fstat(pass_fds[0])
            results = Path(command[command.index("--output") + 1])
            results.mkdir()
            (results / "report.json").write_text(json.dumps({"outer_test": {"status": "completed"}}),
                                                 encoding="utf-8")
            (results / "best_checkpoint.bin").touch()
            (results / "best_checkpoint.config.json").touch()
            return subprocess.CompletedProcess(command, 0)

        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            (data / "IMG").mkdir(parents=True)
            (data / "driving_log.csv").touch()
            argv = ["launcher", "--data-dir", str(data), "--output", str(Path(tmp) / "runs"),
                    "--", "--trials", "1"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                    patch.object(launcher, "choose_gpu", return_value=(2, "GPU-idle-2")) as gpu, \
                    patch.object(launcher.subprocess, "run", side_effect=train) as launch:
                self.assertEqual(launcher.main(), 0)
                self.assertEqual(launcher.main(), 0)
                self.assertEqual(gpu.call_count, 1)
                self.assertEqual(launch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
