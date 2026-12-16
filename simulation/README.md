# Panda 移动避障与带载搬运

[搬运回放](media/loaded.mp4) · [抓取回放](media/transfer.mp4) · [验收报告](PHASE1_ACCEPTANCE.md) · [GPU 汇总](gpu100-summary.json)

两个视频来自早期 CPU 仿真，展示动作流程。下列 GPU 数据来自另行运行的 RTX 4090 批测。

## 两组实验回答不同问题

1. predictive_spatial.py 测试移动障碍出现后能否找到满足约束的空间路径。cuRobo 尝试按预测扫掠区域生成路径，也可用静态场景生成候选，候选仍需经过 CPU 样条处理与 MuJoCo 复查。主场景 18/18、留出场景 17/18、加速场景 16/18，共 51/54。三场拒绝保留为失败，采样中未检测到接触。最长检查约 457 ms。
2. phase1.py 测试夹持方块时能否避开横穿的球并放到目标点。持续检查前方路径，发现风险后停稳并保持夹持，后台从停稳关节状态重新规划。复查机械臂和方块后恢复，无可行解时保持。球的位置来自仿真，方向固定，速度、尺寸、出现时间和起终点在限定范围内变化。100 个种子全部完成并发生重规划，最小采样间隙 52.36 mm，放置误差 P95 为 3.96 mm。另测了无干扰与目标封堵。

100 次后台任务都超过 100 ms，413472 次控制计算中有 143 次超过 2 ms。实验实现了持续检查与停车后异步重规划，未验证不停步换轨、硬实时或真机运行。根目录 ROS 2 模拟控制器实验单独运行，未接入本带载任务。

## 复现

从仓库根目录进入 simulation。使用已安装 cuRobo 0.7.8、PyTorch 2.4.0 和 Warp 1.7.2 的环境。模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/franka_emika_panda)，保留其 [许可证](model/LICENSE)。已下载时可把 franka_emika_panda 目录作为 prepare_model.py 的参数。

~~~bash
cd simulation
source ../.venv-curobo/bin/activate
python -m pip install mujoco==3.2.7 scipy numpy matplotlib pillow imageio imageio-ffmpeg
python prepare_model.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
python -m unittest test_spatial test_joint_safety -q
python phase1.py --count 1
srun --gpus=1 python predictive_spatial.py --gpu
srun --gpus=1 python phase1.py --gpu --count 100
~~~

单机已分配 GPU 时可去掉 srun 前缀。CPU 对照使用逆运动学与样条，可运行 python phase1.py --count 100 --jobs 4。单场复核中默认线程配置曾出现横穿及无干扰场景均保持停止，检查有超时。限制线程后复跑两场均放置成功，封堵场景按预期保持。计算负载可能影响结果，请保留失败记录。

每次带载测试创建独立的 phase1-* 目录。查看 report.json、runs.csv 和 runs.jsonl。首场成功恢复后，用 python render_loaded.py 目录路径 生成该次回放。Linux 中文字幕需要 Noto Sans CJK 字体。loaded.py 和 loaded_async.py 保留早期实现，当前验收以 phase1.py 为准。
