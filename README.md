# cuRobo Panda motion planning

This project tests whether a seven-joint Franka Panda can resume a motion after a new obstacle blocks its path. cuRobo generates trajectories, MuJoCo supplies simulated depth and replay, and a ROS 2 mock controller reports the stopped joint positions used for the next plan.

[中文导读](docs/PROJECT_GUIDE_ZH.md) · [复现实验](PROJECT_WALKTHROUGH.md) · [Implementation notes](docs/IMPLEMENTATION.md) · [Watch the detour](experiments/results/curobo_dynamic_replanning.mp4)

![Panda replanning around a box](experiments/results/curobo_dynamic_replanning.png)

| Experiment | Recorded result | Scope |
|---|---|---|
| [Planning comparison](experiments/results/PLANNER_COMPARISON.md) | cuRobo 34.39 ms vs RRTConnect 42.49 ms median | 20 trials each on one task |
| [Dynamic replanning](experiments/results/MULTISCENE_BENCHMARK.md) | 28/30 completed, median 71.62 ms for successes | Fixed scene set, including two failures |
| [Online depth handoff](docs/planning-batch-178.md) | 5/5 runs exited successfully | Simulated controller, one fixture |

The basic benchmark uses a fixed start configuration and end-effector goal in the cuRobo table scene.

## Carrying a payload past a moving obstacle

[Simulation guide](simulation/README.md) · [100-scene results](simulation/PHASE1_ACCEPTANCE.md) · [Watch the RTX 4090 trial](simulation/gpu-replay/crossing.mp4)

[![Panda rerouting a payload during a crossing](simulation/gpu-replay/crossing.png)](simulation/gpu-replay/crossing.mp4)

The clip replays seed 0 at half speed in MuJoCo. The dashed line shows the original straight crossing and the green trace follows the recorded block center. The measured minimum gap was 90.53 mm for this trial. Final placement error was 3.51 mm.

The controller checks the route during transport, stops on predicted conflict, keeps gripping the block and rechecks the new trajectory before resuming. The RTX 4090 batch completed 100 of 100 bounded crossing scenarios. The smallest sampled clearance was 52.36 mm. Control computation exceeded 2 ms in 143 of 413,472 cycles. The simulation uses obstacle positions from MuJoCo and does not establish hard real-time operation.

## Run the benchmark

Use a CUDA GPU with cuRobo 0.7.8, PyTorch and NumPy installed. The script locates the checkout automatically.

```bash
python experiments/curobo_benchmark.py --runs 20
```

After warm-up, the script records solve time, joint path length and trajectory duration. See experiments/results/ for per-trial CSV and summary JSON files.

## Panda trajectory and MuJoCo replay

[Watch the replay](experiments/results/panda_curobo_demo.mp4) | [Inspect the metrics](experiments/results/panda_curobo_metrics.json)

![Seven joint profiles](experiments/results/panda_curobo_joint_plot.png)

In the recorded RTX 4090 run, cuRobo produced 62 samples at 20 ms intervals. The trajectory spans 1.22 s. The reported 37.532 ms is the solver time for this run. The video slows playback and holds the final frame. MuJoCo displays planned joint positions without simulating a torque controller.

### Reproduce the replay

The launcher expects Slurm, CUDA, and a .venv-curobo environment with cuRobo 0.7.8, PyTorch, Warp 1.7.2, MuJoCo 3.2.7, NumPy, Matplotlib, imageio and imageio-ffmpeg.

From the project root, prepare the replay model from a local cuRobo 0.7.8 checkout. The copy omits incompatible inertial tags and is intended only for kinematic playback. Use --no-video to skip rendering and the model check.

```bash
python - <<'PY'
from pathlib import Path
from shutil import copyfile
import xml.etree.ElementTree as ET

src = Path("third_party/curobo/src/curobo/content/assets/robot/franka_description")
dst = Path("experiments/generated/franka")
tree = ET.parse(src / "franka_panda.urdf")
dst.mkdir(parents=True, exist_ok=True)
for mesh in (src / "meshes/collision").glob("*.obj"):
    copyfile(mesh, dst / mesh.name)
for link in tree.findall("link"):
    for inertia in link.findall("inertial"):
        link.remove(inertia)
tree.write(dst / "franka_panda_mujoco.urdf", encoding="utf-8", xml_declaration=True)
PY
srun --gpus=1 bash run_demo.sh
```

The run writes the joint trajectory CSV, metrics, plot, poster and MP4 under experiments/results/. Existing demo outputs there are replaced.

[GPU benchmark results and configuration](docs/stage2-benchmark.md)

## MoveIt 2 and OMPL baseline

With a ROS 2 Humble / MoveIt Panda Apptainer environment at container/rootfs/ubuntu22, run `bash run_ompl_baseline.sh`. Then use the cuRobo environment and a Slurm GPU allocation to run `srun --gpus=1 bash run_planner_comparison.sh`.

[Read the 20-trial comparison](experiments/results/PLANNER_COMPARISON.md) or [inspect the ROS package](ros2_ws/src/planner_benchmark).

## Static obstacles and dynamic replanning

Run `srun --gpus=1 bash run_obstacle_benchmark.sh` for the static obstacle benchmark. With the replay model prepared, run `srun --gpus=1 bash run_obstacle_visualization.sh` for the cubby scene or `srun --gpus=1 bash run_dynamic_replanning.sh` to insert a blocker along the original path and plan again.

[Watch the replanning replay](experiments/results/curobo_dynamic_replanning.mp4) or [inspect the recorded metrics](experiments/results/curobo_dynamic_replanning_metrics.json). The distance metric measures the end effector to the obstacle center.

## From a new depth frame to a resumed trajectory

After motion starts, the mock client requests a simulated depth frame. A known box size and a segmentation mask help estimate the obstacle center. The client cancels the old goal and waits for stable joint feedback. cuRobo plans from that observed configuration. The same controller receives the new trajectory.

Run each command from the project root with Slurm, the GPU environment and the ROS 2 mock environment prepared. The paired run generates the CSV used by the [repeat tests](docs/planning-batch-178.md).

```bash
srun --gpus=1 bash run_multiscene_benchmark.sh
srun --gpus=1 env PANDA_DEPTH_PAIRED=1 bash run_multiscene_benchmark.sh
srun --gpus=1 env PANDA_ONLINE_DEPTH=1 bash run_mock_replan_handoff.sh
srun --gpus=1 bash run_online_depth_repeats.sh 5
```

This simulation uses a prevalidated obstacle and slowed execution. It does not establish continuous moving-obstacle avoidance, real-time deadlines or physical stopping performance. Keep the ROS graph isolated from hardware.

## References

[cuRobo](https://github.com/NVlabs/curobo) · [MoveIt 2](https://github.com/moveit/moveit2) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [Source snapshot](https://github.com/Ykio427/panda-motion-planning/tree/9995ae4c9b94d1873bb3a8211b6dd8e9cbfea11b)
