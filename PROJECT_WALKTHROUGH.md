# Panda 运动规划实验复现

先看[动态绕行视频](experiments/results/curobo_dynamic_replanning.mp4)。旧轨迹会穿过新增箱体。程序保留目标，更新碰撞世界，从新的起点再次规划。下列实验按依赖顺序排列。在仓库根目录执行，先备份需要保留的同名结果。

## 1. 准备 GPU 环境

记录环境为 Ubuntu 22.04、Python 3.10、RTX 4090、CUDA 12.4、PyTorch 2.4.0 和 cuRobo 0.7.8。需要匹配的 NVIDIA 驱动、nvcc 和 C++ 编译器。Warp 1.7.2 在本次驱动环境中可识别 GPU。已准备好源码的环境跳过下载。

```bash
bash setup_curobo_source.sh
python3 -m venv .venv-curobo
source .venv-curobo/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install setuptools wheel setuptools_scm ninja numpy warp-lang==1.7.2 mujoco==3.2.7 matplotlib imageio imageio-ffmpeg
TORCH_CUDA_ARCH_LIST=8.9 python -m pip install --no-build-isolation -e third_party/curobo
python -m pip check
```

8.9 对应本实验显卡。按 [README 的模型准备步骤](README.md#reproduce-the-replay)生成回放模型。容器、虚拟环境和第三方源码都需自行准备。下文的 srun 命令从 Slurm 登录节点提交，已有 GPU 作业时直接执行后面的命令。

## 2. 从基础规划到新增障碍

```bash
srun --gpus=1 bash run_demo.sh
srun --gpus=1 .venv-curobo/bin/python experiments/curobo_benchmark.py --runs 20
srun --gpus=1 bash run_obstacle_benchmark.sh
srun --gpus=1 bash run_obstacle_visualization.sh
srun --gpus=1 bash run_dynamic_replanning.sh
srun --gpus=1 env PANDA_DEPTH_OBSTACLE=1 bash run_dynamic_replanning.sh
```

先看轨迹点数和时间间隔，再检查输出中的 obstacle_source。深度模式应为 simulated_depth。末端到箱体中心的距离只能说明绕行趋势。

## 3. 多场景与配对复测

```bash
srun --gpus=1 bash run_multiscene_benchmark.sh
srun --gpus=1 env PANDA_DEPTH_PAIRED=1 bash run_multiscene_benchmark.sh
```

检查 experiments/results/depth_paired_runs.csv。配对实验中有 29 个场景进入深度分支，28 个成功，一个逆运动学求解失败。另一个场景未构造出有效障碍，保留在 30 个场景的分母内。按[批测记录](docs/planning-batch-178.md)复测。若新 CSV 没有唯一匹配的失败样本，可用 --scene 加 1 到 30 的场景编号指定复测，并单独记录选取依据。

## 4. ROS 2 模拟执行

在 container/rootfs/ubuntu22 准备 Apptainer 环境。确认 ROS 2 Humble、MoveIt 2、Panda 配置、ros2_control、控制器、colcon 和 rclpy 可用。基础容器定义不能代替这些检查。只在隔离的仿真网络运行。

```bash
bash run_ompl_baseline.sh
srun --gpus=1 bash run_planner_comparison.sh
srun --gpus=1 env PANDA_ONLINE_DEPTH=1 bash run_mock_replan_handoff.sh
srun --gpus=1 bash run_online_depth_repeats.sh 5
```

检查旧动作 CANCELED、新动作 SUCCEEDED、接续起点误差和反馈样本数，并确认进程正常退出。批次目录内的 status.csv 记录每轮退出码。动作成功后进程超时仍应记为异常。

[中文导读](docs/PROJECT_GUIDE_ZH.md) · [实现说明](docs/IMPLEMENTATION.md)
