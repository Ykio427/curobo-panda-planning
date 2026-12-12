# cuRobo Panda motion planning

The benchmark uses a fixed start configuration and end-effector goal in the cuRobo table scene.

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
