# Depth replanning repeat tests

Slurm job 178 completed both simulation batches. Counts below come from its terminal summary.

| Test | What was held fixed or repeated | Result |
|---|---|---|
| Paired IK replay | Recreate the scene selected from the earlier truth-success/depth-IK_FAIL record. Use the same prepared initial trajectory and blocker within the batch. Alternate branch order across 10 pairs. | Ground truth 10/10 SUCCESS, simulated depth 10/10 SUCCESS |
| Online depth handoff | Start the online simulated-depth handoff runner five times. Each run exercises motion, depth capture, cancellation, replanning from the observed stopped state and resumed mock execution. | Exit codes for trials 1 through 5 were 0, 0, 0, 0, 0 |

The earlier IK failure did not recur under this replay protocol. Its cause remains unresolved. These ten pairs cover one selected scene. The original multi-scene counts remain the relevant evidence for performance across scenes.

All five handoff runs returned success. This batch observed no failing stage to rank. It measures simulation repeatability with the Panda mock controller.

## Reproduce inside a GPU allocation

Run from the project root with the project environment active and the original paired CSV available.

```bash
python experiments/repeat_depth_pair.py --paired-csv experiments/results/depth_paired_runs.csv --repeats 10
bash run_online_depth_repeats.sh 5
```

The job log reported `IK_exit=0` and `Handoff_exit=0`. The server stores the IK replay output under `experiments/results/repeat_depth_pair/` and this handoff batch under `experiments/results/online_depth_batch.bvTCVDw5/`.
