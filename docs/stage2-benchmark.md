# Panda benchmark on RTX 4090

Slurm job 446 completed 20 out of 20 trials on one fixed Panda task. The launcher passed eight unit tests before requesting the GPU. Values below are rounded from the job's console summary.

| Measurement | P50 | P95 |
|---|---:|---:|
| cuRobo solver | 35.41 ms | 37.29 ms |
| Synchronized planning call | 55.71 ms | 60.39 ms |

Warm-up took 7.179 s. The planning call excludes warm-up, world construction, playback and file output. Mean joint path length was 0.7144 rad and mean planned duration was 1.22 s.

Run from the checkout with cuRobo 0.7.8 and CUDA available:

```bash
python experiments/curobo_benchmark.py --runs 20
```

The shared defaults are in experiments/panda_plan.json. Use --config to override individual fields and --output-dir to select a fresh results directory.
