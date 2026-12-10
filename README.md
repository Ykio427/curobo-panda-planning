# cuRobo Panda motion planning

This first release of the Panda planning experiments benchmarks a fixed start configuration and end-effector goal in the cuRobo table scene.

## Run the benchmark

Use a CUDA GPU with cuRobo 0.7.8, PyTorch and NumPy installed. Set the PROJECT path in experiments/curobo_benchmark.py to your checkout before running.

```bash
python experiments/curobo_benchmark.py --runs 20
```

After warm-up, the script records solve time, joint path length and trajectory duration. See experiments/results/ for per-trial CSV and summary JSON files.
