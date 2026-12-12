"""CPU-only contract tests. No ROS, cuRobo or CUDA required."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from curobo_benchmark import run_batch, summarize
from panda_task import load_settings, timed_call


class PandaTests(unittest.TestCase):
    def test_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "override.json"
            path.write_text('{"runs": 3, "timeout_s": 4}')
            cfg = load_settings(path, 2)
            self.assertEqual((cfg["runs"], cfg["timeout_s"]), (2, 4))
            for bad in [{"runs": 0}, {"runs": True}, {"max_attempts": -1},
                        {"foo": 1}, {"start_offset_rad": [1]}, {"timeout_s": float("nan")},
                        {"time_dilation_factor": 2}, {"interpolation_dt_s": 0}]:
                path.write_text(json.dumps(bad))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load_settings(path)

    def test_timing(self):
        events = []
        ticks = iter([1.0, 1.125])
        def clock():
            events.append("clock")
            return next(ticks)
        _, ms = timed_call(lambda: events.append("solve"), lambda: events.append("sync"), clock)
        self.assertEqual(events, ["sync", "clock", "solve", "sync", "clock"])
        self.assertEqual(ms, 125)

    def batch(self, outcomes):
        def solve():
            good = next(it)
            result = Mock(solve_time=0.012 if good else None, status="IK_FAIL", interpolation_dt=0.02)
            result.success.item.return_value = good
            pos = result.get_interpolated_plan.return_value.position
            pos.detach.return_value.cpu.return_value.numpy.return_value = np.array([[0]*7, [3,4,0,0,0,0,0]])
            return result, 15 if good else 99
        it = iter(outcomes)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            rc = run_batch(solve, load_settings(runs=len(outcomes)), 123, "fixture", out)
            with (out / "curobo_runs.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            return rc, rows, json.loads((out / "curobo_benchmark_metrics.json").read_text())

    def test_mixed(self):
        rc, rows, report = self.batch([False, True])
        self.assertEqual((rc, len(rows), report["success_rate_percent"]), (0, 2, 50))
        self.assertEqual(report["failure_counts"], {"IK_FAIL": 1})
        self.assertEqual(report["planning_latency_p50_ms"], 12)
        self.assertEqual(report["plan_wall_p95_ms"], 15)
        self.assertEqual(report["mean_joint_path_length_rad"], 5)
        self.assertEqual(report["mean_trajectory_duration_s"], 0.02)

    def test_all_failed(self):
        rc, rows, report = self.batch([False, False])
        self.assertEqual(rc, 1)
        self.assertIsNone(report["planning_latency_p50_ms"])
        self.assertIsNone(report["mean_joint_path_length_rad"])
        self.assertEqual(rows[0]["latency_ms"], "")

    def test_interrupted_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "curobo_benchmark_metrics.json"
            path.write_text('{"successful_runs": 20}')
            with self.assertRaises(RuntimeError):
                run_batch(Mock(side_effect=RuntimeError("device lost")), load_settings(), 1, "fixture", out)
            self.assertEqual(json.loads(path.read_text())["state"], "incomplete")

    def test_invalid_trajectory(self):
        result = Mock(solve_time=0.01, interpolation_dt=0.02)
        result.success.item.return_value = True
        for arr in (np.zeros((0, 7)), np.zeros((2, 6)), np.full((2, 7), np.nan)):
            result.get_interpolated_plan.return_value.position.detach.return_value.cpu.return_value.numpy.return_value = arr
            self.assertEqual(summarize(result, 10)["status"], "INVALID_TRAJECTORY")

    def test_missing_solver_time(self):
        result = Mock(solve_time=float("nan"), status="IK_FAIL")
        result.success.item.return_value = False
        self.assertIsNone(summarize(result, 12)["latency_ms"])

    def test_all_success(self):
        rc, _, report = self.batch([True, True])
        self.assertEqual((rc, report["successful_runs"], report["failure_counts"]), (0, 2, {}))


if __name__ == "__main__":
    unittest.main()
