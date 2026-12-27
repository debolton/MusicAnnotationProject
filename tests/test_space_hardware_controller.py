import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path


path = Path(__file__).resolve().parents[1] / ".github/scripts/space_hardware_controller.py"
spec = importlib.util.spec_from_file_location("space_hardware_controller", path)
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


class ControllerTests(unittest.TestCase):
    def test_gpu_requests_sleep_and_verifies_runtime(self):
        calls = []

        def request(url, token, data=None):
            calls.append((url, data))
            return {"stage": "RUNNING", "hardware": {"current": "t4-small", "requested": "t4-small"}, "gcTimeout": 900}

        with patch.object(controller, "request", side_effect=request):
            controller.run("owner/space", "token", "t4-small")
        self.assertEqual(calls[0][1], {"flavor": "t4-small", "sleepTimeSeconds": 900})
        self.assertTrue(calls[1][0].endswith("/runtime"))

    def test_unverified_gpu_rolls_back_and_verifies_cpu(self):
        calls = []

        def request(url, token, data=None):
            calls.append(data)
            if data and data["flavor"] == "t4-small":
                raise OSError("network")
            return {"stage": "RUNNING", "hardware": {"current": "cpu-basic", "requested": "cpu-basic"}}

        with patch.object(controller, "request", side_effect=request):
            with self.assertRaises(controller.ControllerFailure) as error:
                controller.run("owner/space", "token", "t4-small")
        self.assertTrue(error.exception.rollback_verified)
        self.assertEqual(calls, [{"flavor": "t4-small", "sleepTimeSeconds": 900}, {"flavor": "cpu-basic"}, None])

    def test_cpu_change_does_not_set_gpu_sleep_or_rollback(self):
        with patch.object(controller, "request", side_effect=OSError("network")) as request:
            with self.assertRaises(controller.ControllerFailure):
                controller.run("owner/space", "token", "cpu-basic")
        self.assertEqual(request.call_args.args[2], {"flavor": "cpu-basic"})
        self.assertEqual(request.call_count, 1)

    def test_missing_gpu_sleep_timeout_triggers_cpu_rollback(self):
        calls = []

        def request(url, token, data=None):
            calls.append(data)
            if data is not None:
                return {}
            if any(call == {"flavor": "cpu-basic"} for call in calls):
                return {"stage": "RUNNING", "hardware": {"current": "cpu-basic", "requested": "cpu-basic"}}
            return {"stage": "RUNNING", "hardware": {"current": "t4-small", "requested": "t4-small"}, "gcTimeout": None}

        with patch.object(controller, "request", side_effect=request), \
             patch.object(controller.time, "monotonic", side_effect=[0, 0, 2, 2, 2]), \
             patch.object(controller.time, "sleep"):
            with self.assertRaises(controller.ControllerFailure) as error:
                controller.run("owner/space", "token", "t4-small", timeout=1)
        self.assertTrue(error.exception.rollback_verified)
        self.assertIn({"flavor": "cpu-basic"}, calls)


if __name__ == "__main__":
    unittest.main()
