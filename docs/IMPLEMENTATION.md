# How the Panda experiments fit together

## Planning and timing

[Task settings](../experiments/panda_plan.json) define the fixed benchmark. The [runner](../experiments/curobo_benchmark.py) separates solver time from the synchronized planning call. [Job 446](stage2-benchmark.md) measured medians of 35.41 and 55.71 ms respectively. Both exclude warm-up, scene construction, playback and file output. The earlier [comparison](../experiments/results/PLANNER_COMPARISON.md) used a separate run. RRTConnect is a fast feasible-path baseline. The results apply to one task and parameter set.

## Obstacle selection

[Dynamic replanning](../experiments/curobo_dynamic_replanning.py) tests whether the current configuration remains valid, a later waypoint becomes invalid due to a world collision, and the original terminal configuration remains valid. A box near a future end-effector position may already intersect another link. In that case the planner can report INVALID_START_STATE_WORLD_COLLISION. A valid terminal configuration alone cannot guarantee solver convergence.

The [30-scene run](../experiments/results/multiscene_runs.csv) retained one NO_VALID_BLOCKER and one IK failure. The smallest reported end-effector to box-center distance across successes was about 8.18 cm. This metric omits link geometry and box extent. The fixed seed supports reproduction on a small test set. Solver outcomes can still vary.

## Depth and controller feedback

1. [Depth projection](../experiments/depth_projection.py) and the [MuJoCo fixture](../experiments/mujoco_depth_fixture.py) convert labeled depth samples into a box-center estimate.
2. The [mock action client](../experiments/mock_cancel_probe.py) checks movement and requests a frame from the [runtime fixture](../experiments/runtime_depth_fixture.py).
3. The client cancels the action and observes stable joint positions. [Replanning](../experiments/replan_from_stop.py) uses these measurements as its start.
4. The [handoff launcher](../run_mock_replan_handoff.sh) coordinates the processes. Inspect capture, cancellation, stable observation, solve time and resumed feedback separately. Cancellation and stable observation share a time origin.
5. [Paired replay](../experiments/repeat_depth_pair.py) alternates branch order. The [recorded repeats](planning-batch-178.md) cover one selected scene and cannot establish a general failure probability.

[Run instructions](../PROJECT_WALKTHROUGH.md)
