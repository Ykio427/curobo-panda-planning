"""Shared settings and synchronized timing for the Panda table task."""
import json
import math
from pathlib import Path
from time import perf_counter

DEFAULT = Path(__file__).with_name("panda_plan.json")
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]


def load_settings(path=None, runs=None):
    cfg = json.loads(DEFAULT.read_text(encoding="utf-8-sig"))
    if path:
        patch = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(patch, dict) or patch.keys() - cfg.keys():
            raise ValueError("Expected a JSON object with known Panda settings")
        cfg.update(patch)
    if runs is not None:
        cfg["runs"] = runs
    for key in ("runs", "max_attempts"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    def finite(x):
        return type(x) in (float, int) and math.isfinite(x)
    for key in ("timeout_s", "interpolation_dt_s", "time_dilation_factor"):
        if not finite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if cfg["time_dilation_factor"] > 1:
        raise ValueError("time_dilation_factor must be <= 1")
    offsets = cfg["start_offset_rad"]
    if not isinstance(offsets, list) or len(offsets) != 7 or not all(map(finite, offsets)):
        raise ValueError("Expected seven finite start offsets in radians")
    return cfg


def timed_call(call, sync, clock=perf_counter):
    sync()
    before = clock()
    value = call()
    sync()
    return value, (clock() - before) * 1000


def prepare(cfg):
    import torch
    from curobo.types.base import TensorDeviceType
    from curobo.types.math import Pose
    from curobo.types.robot import JointState
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

    device = torch.device("cuda:0")
    planner = MotionGen(MotionGenConfig.load_from_robot_config(
        "franka.yml", "collision_table.yml", TensorDeviceType(device=device),
        interpolation_dt=cfg["interpolation_dt_s"], interpolation_steps=10000,
        use_cuda_graph=True,
    ))
    def sync():
        torch.cuda.synchronize(device)
    _, warmup_ms = timed_call(planner.warmup, sync)
    retract = planner.get_retract_config().view(1, -1)
    kin = planner.compute_kinematics(JointState.from_position(retract))
    goal = Pose(kin.ee_pos_seq.squeeze(), quaternion=kin.ee_quat_seq.squeeze())
    start = JointState.from_position(retract.clone(), joint_names=JOINT_NAMES)
    start.position[0] += start.position.new_tensor(cfg["start_offset_rad"])

    def solve():
        options = MotionGenPlanConfig(max_attempts=cfg["max_attempts"],
            timeout=cfg["timeout_s"], time_dilation_factor=cfg["time_dilation_factor"])
        return timed_call(lambda: planner.plan_single(start, goal, options), sync)

    return solve, warmup_ms
