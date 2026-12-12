#!/usr/bin/env python3
"""Repeatable cuRobo benchmark for the same Panda task used by OMPL."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import math

import numpy as np

from panda_task import load_settings, prepare

PROJECT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT / "experiments/results"
RUNS_PATH = RESULT_DIR / "curobo_runs.csv"
METRICS_PATH = RESULT_DIR / "curobo_benchmark_metrics.json"


def summarize(result, wall_ms):
    success = bool(result.success.item())
    elapsed = getattr(result, "solve_time", None)
    if elapsed is not None and (not math.isfinite(float(elapsed)) or float(elapsed) < 0):
        elapsed = None
    row = {
        "success": success,
        "status": "SUCCESS" if success else str(result.status or "UNKNOWN"),
        "latency_ms": None if elapsed is None else float(elapsed) * 1000,
        "plan_wall_ms": wall_ms,
    }
    if not success:
        return row
    trajectory = result.get_interpolated_plan()
    positions = trajectory.position.detach().cpu().numpy()
    dt = float(result.interpolation_dt)
    if (positions.ndim != 2 or positions.shape[1] != 7 or len(positions) < 1
            or not np.isfinite(positions).all() or not math.isfinite(dt) or dt <= 0):
        return {**row, "success": False, "status": "INVALID_TRAJECTORY"}
    segment_length = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    return {
        **row,
        "path_length_rad": float(segment_length.sum()),
        "duration_s": float(max(positions.shape[0] - 1, 0) * dt),
        "trajectory_points": int(positions.shape[0]),
    }


def aggregate(rows):
    if not rows:
        raise ValueError("Expected at least one trial")
    good = [row for row in rows if row["success"]]
    metrics = {
        "runs": len(rows),
        "successful_runs": len(good),
        "success_rate_percent": 100.0 * len(good) / len(rows),
        "failure_counts": dict(Counter(row["status"] for row in rows if not row["success"])),
    }
    for key, prefix in (("latency_ms", "planning_latency"), ("plan_wall_ms", "plan_wall")):
        values = [r[key] for r in good if r[key] is not None]
        metrics[prefix + "_count"] = len(values)
        metrics[prefix + "_mean_ms"] = float(np.mean(values)) if values else None
        for q in (50, 95):
            metrics[f"{prefix}_p{q}_ms"] = float(np.percentile(values, q)) if values else None
    for key, label in (("path_length_rad", "mean_joint_path_length_rad"),
                       ("duration_s", "mean_trajectory_duration_s")):
        metrics[label] = float(np.mean([r[key] for r in good])) if good else None
    return metrics


def mark_pending(out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    (out / METRICS_PATH.name).write_text(
        json.dumps({"state": "incomplete", "settings": cfg}), encoding="utf-8")


def run_batch(solve, cfg, warmup_ms, gpu, out):
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / RUNS_PATH.name
    metrics_path = out / METRICS_PATH.name
    fields = ["run", "success", "latency_ms", "path_length_rad", "duration_s",
              "trajectory_points", "status", "plan_wall_ms"]
    # Invalidate an earlier success before streaming a new run to the same directory.
    mark_pending(out, cfg)
    rows = []
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(1, cfg["runs"] + 1):
            result, wall_ms = solve()
            row = summarize(result, wall_ms)
            writer.writerow({"run": index, **row})
            stream.flush()
            rows.append(row)
            print(f"run {index}/{cfg['runs']} {row['status']} wall={wall_ms:.2f} ms")
    metrics = {
        "state": "complete", "planner": "cuRobo 0.7.8", "robot": "Franka Panda", "gpu": gpu,
        "settings": cfg, "warmup_ms": warmup_ms,
        "timing_scope": "Successful trials only. latency_ms uses result.solve_time. "
                        "plan_wall_ms brackets plan_single with CUDA synchronization. "
                        "Both exclude warmup, world construction, playback and file output.",
        **aggregate(rows),
    }
    report = json.dumps(metrics, indent=2, allow_nan=False)
    metrics_path.write_text(report + "\n", encoding="utf-8")
    print(report, csv_path, metrics_path, sep="\n")
    return 0 if metrics["successful_runs"] and metrics["planning_latency_count"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR)
    args = parser.parse_args()
    try:
        cfg = load_settings(args.config, args.runs)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    mark_pending(args.output_dir, cfg)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run inside a GPU allocation.")
    solve, warmup_ms = prepare(cfg)
    return run_batch(solve, cfg, warmup_ms, torch.cuda.get_device_name(0), args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
